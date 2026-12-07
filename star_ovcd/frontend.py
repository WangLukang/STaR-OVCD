"""Frozen SAM 3 and SAT-493M DINOv3 extraction on the native image grid."""

import gc
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BUILDING_GROUPS = (("ground", "road", "vegetation"), ("building", "roof", "house"))
BUILDING_PROPOSALS = ("building", "rooftop", "house", "urban structure")


def configure():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def semantic_response(state, confidence, shape):
    """Preserve native score dtype and the published presence-weighted readout."""
    value = torch.zeros(shape, device=state["object_score"].device)
    for mask, score in zip(state["masks_logits"], state["object_score"]):
        if bool(score > confidence):
            mask = mask.squeeze()
            if tuple(mask.shape) != tuple(shape):
                mask = F.interpolate(
                    mask[None, None], size=shape, mode="bilinear", align_corners=False
                ).squeeze()
            value = torch.maximum(value, mask * score)
    semantic = state["semantic_mask_logits"]
    if semantic.shape[-2:] != tuple(shape):
        semantic = F.interpolate(
            semantic.reshape(1, 1, *semantic.shape[-2:]),
            size=shape,
            mode="bilinear",
            align_corners=False,
        )
    return torch.maximum(value, semantic.squeeze()) * state["presence_score"]


class Frontend:
    def __init__(self, sam_source, sam_checkpoint, dino_checkpoint):
        configure()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The paper frontend requires a CUDA GPU with BF16 support."
            )
        self.device = torch.device("cuda")
        root = Path(sam_source).resolve()
        sys.path.insert(0, str(root))
        import sam3
        from sam3.model.sam3_image_processor import Sam3Processor

        if not Path(sam3.__file__).resolve().is_relative_to(root):
            raise RuntimeError(
                "A different SAM 3 installation is shadowing --sam-source."
            )
        model = sam3.build_sam3_image_model(
            bpe_path=str(root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
            checkpoint_path=None,
            load_from_HF=False,
            device="cpu",
            eval_mode=True,
        )
        payload = torch.load(sam_checkpoint, map_location="cpu", weights_only=True)
        if "model" in payload and isinstance(payload["model"], dict):
            payload = payload["model"]
        translated = {}
        for key, value in payload.items():
            if key.startswith("detector."):
                translated[key[len("detector.") :]] = value
            elif key.startswith("tracker."):
                translated[
                    "inst_interactive_predictor.model." + key[len("tracker.") :]
                ] = value
        incompatible = model.load_state_dict(translated, strict=False)
        missing = set(incompatible.missing_keys) & set(dict(model.named_parameters()))
        if missing:
            raise ValueError(
                "Missing SAM trained parameters: " + str(sorted(missing)[:10])
            )
        self.sam = model.requires_grad_(False).eval().to(self.device)
        self.processor = Sam3Processor(
            self.sam, confidence_threshold=0.1, device="cuda"
        )
        if self.processor.resolution != 1008:
            raise ValueError("Expected the pinned 1008-pixel SAM 3 processor.")
        del payload, translated
        self.dino_checkpoint = str(dino_checkpoint)
        self.dino = None
        self.text_cache = {}

    @torch.inference_mode()
    def features(self, images):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self.dino is None:
            import timm

            self.dino = (
                timm.create_model(
                    "vit_large_patch16_dinov3.sat493m",
                    features_only=True,
                    out_indices=(23,),
                    pretrained=True,
                    pretrained_cfg_overlay={"file": self.dino_checkpoint},
                    dynamic_img_size=True,
                )
                .requires_grad_(False)
                .eval()
                .to(self.device)
            )
            if getattr(self.dino, "norm", None) is not False:
                raise ValueError("Raw pre-final-LayerNorm features are required.")
        mean = torch.tensor((0.430, 0.411, 0.296))[:, None, None]
        std = torch.tensor((0.213, 0.156, 0.143))[:, None, None]
        values = []
        for image in images:
            x = torch.from_numpy(
                np.asarray(image, dtype=np.float32).copy() / 255.0
            ).permute(2, 0, 1)
            x = ((x - mean) / std)[None].to(self.device)
            with torch.autocast("cuda", dtype=torch.float16):
                values.append(self.dino(x)[-1][0].float())
        return torch.stack(values)

    @torch.inference_mode()
    def features_group(self, pairs):
        """Preserve the paper's LEVIR batch: eight T1 followed by eight T2 images."""
        if not 1 <= len(pairs) <= 8:
            raise ValueError("LEVIR uses groups of eight pairs")
        if self.dino is None:
            self.features(pairs[0])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        padded = [pairs[i % len(pairs)] for i in range(8)]
        mean = torch.tensor((0.430, 0.411, 0.296))[:, None, None]
        std = torch.tensor((0.213, 0.156, 0.143))[:, None, None]
        images = [p[d] for d in (0, 1) for p in padded]
        x = torch.stack(
            [
                (
                    torch.from_numpy(
                        np.asarray(im, dtype=np.float32).copy() / 255.0
                    ).permute(2, 0, 1)
                    - mean
                )
                / std
                for im in images
            ]
        ).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            y = self.dino(x)[-1].float()
        return torch.stack([torch.stack((y[i], y[i + 8])) for i in range(len(pairs))])

    @torch.inference_mode()
    def candidates(self, images, prompts):
        # Candidate text encodings are FP32; masks are produced with BF16.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        p = self.processor
        p.confidence_threshold = 0.1
        words = tuple(dict.fromkeys(w for group in prompts.values() for w in group))
        with torch.autocast("cuda", enabled=False):
            for word in words:
                if word not in self.text_cache:
                    self.text_cache[word] = p.model.backbone.forward_text(
                        [word], device="cuda"
                    )
        result = {q: [] for q in prompts}
        for image in images:
            date = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = p.set_image(image)
                for word in words:
                    p.reset_all_prompts(state)
                    state["backbone_out"].update(self.text_cache[word])
                    state["geometric_prompt"] = p.model._get_dummy_prompt()
                    state = p._forward_grounding(state)
                    date[word] = dict(
                        instances=state["masks"][:, 0].cpu().numpy().astype(np.uint8),
                        scores=state["scores"].float().cpu().numpy().copy(),
                        semantics=np.rint(
                            state["semantic_mask_logits"]
                            .float()
                            .squeeze()
                            .cpu()
                            .numpy()
                            * 255
                        ).astype(np.uint8),
                        presence=np.float16(
                            state["presence_score"].float().cpu().item()
                        ),
                    )
            for q, group in prompts.items():
                result[q].append([date[w] for w in group])
        return result

    @torch.inference_mode()
    def responses(self, images, groups, *, second=False, native_replay=False):
        # SAM's imported builder enables TF32 on Ampere; explicitly preserve
        # this effective setting instead of depending on import order.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        p = self.processor
        p.confidence_threshold = 0.2
        confidences = (0.2, 0.4) if second else (0.2,)
        words = tuple(dict.fromkeys(w for group in groups for w in group))
        result = {c: [] for c in confidences}
        original = p.model.forward_grounding
        captured = []

        def capture(*args, **kwargs):
            outputs = original(*args, **kwargs)
            captured.append(outputs)
            return outputs

        for image in images:
            word_maps = {c: {} for c in confidences}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = p.set_image(image)
            for word in words:
                captured.clear()
                try:
                    if native_replay:
                        p.model.forward_grounding = capture
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p.reset_all_prompts(state)
                        state = p.set_text_prompt(state=state, prompt=word)
                        if not native_replay:
                            for c in confidences:
                                word_maps[c][word] = (
                                    semantic_response(
                                        state, c, (image.height, image.width)
                                    )
                                    .float()
                                    .cpu()
                                    .numpy()
                                )
                finally:
                    p.model.forward_grounding = original
                if native_replay:
                    out = captured[0]
                    shape = (image.height, image.width)
                    presence = out["presence_logit_dec"].sigmoid().unsqueeze(1)
                    scores = (
                        (out["pred_logits"].sigmoid() * presence)
                        .squeeze(-1)
                        .reshape(-1)
                    )
                    masks = out["pred_masks"].squeeze(0)
                    semantic = (
                        F.interpolate(
                            out["semantic_seg"].squeeze()[None, None],
                            shape,
                            mode="bilinear",
                            align_corners=False,
                        )
                        .sigmoid()
                        .squeeze()
                    )
                    for c in confidences:
                        value = torch.zeros(shape, device=self.device)
                        for m, s in zip(masks, scores):
                            if bool(s > c):
                                mask = (
                                    F.interpolate(
                                        m[None, None],
                                        shape,
                                        mode="bilinear",
                                        align_corners=False,
                                    )
                                    .sigmoid()
                                    .squeeze()
                                )
                                value = torch.maximum(value, mask * s)
                        word_maps[c][word] = (
                            (torch.maximum(value, semantic) * presence.squeeze())
                            .float()
                            .cpu()
                            .numpy()
                        )
            for c in confidences:
                result[c].append(
                    np.stack(
                        [
                            np.maximum.reduce([word_maps[c][w] for w in g])
                            for g in groups
                        ]
                    )
                )
        return {c: np.stack(v) for c, v in result.items()}

    def close(self):
        self.text_cache.clear()
        self.sam = self.processor = self.dino = None
        gc.collect()
        torch.cuda.empty_cache()
