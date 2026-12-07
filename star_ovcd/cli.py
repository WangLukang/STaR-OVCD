import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .data import PACKAGE_ROOT, manifest, pair, truth


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_arrays(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    os.replace(tmp, path)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def prepare(args):
    spec = manifest(args.dataset)
    files = {name for r in spec["records"] for name in r["images"]}
    missing = [n for n in sorted(files) if not (Path(args.data_root) / n).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing image files; see docs/DATA.md: " + str(missing[:8])
        )
    for r in spec["records"]:
        pair(args.data_root, r, spec["side"])
    print(
        f"Validated {len(spec['records'])} {args.dataset} pairs at {spec['side']} pixels. No labels read."
    )


def infer(args):
    import torch
    from . import cstf, dctv
    from .frontend import Frontend, BUILDING_GROUPS, BUILDING_PROPOSALS, configure
    from .threshold import regularized_spec

    spec = manifest(args.dataset)
    rows = spec["records"]
    second = args.dataset == "second"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    weight_info = json.loads((PACKAGE_ROOT / "configs/checkpoints.json").read_text())
    weights = {"sam3": Path(args.sam_checkpoint), "dinov3": Path(args.dino_checkpoint)}
    weight_hash = {k: digest(p) for k, p in weights.items()}
    for k, h in weight_hash.items():
        if h != weight_info[k]["sha256"]:
            raise ValueError(
                f"{k} checkpoint differs from the paper. See configs/checkpoints.json"
            )
    filenames = sorted({name for r in rows for name in r["images"]})
    image_hash = {n: digest(Path(args.data_root) / n) for n in filenames}
    protocol = dict(
        dataset=args.dataset,
        ids=[r["id"] for r in rows],
        images=image_hash,
        weights=weight_hash,
        split_sha256=digest(PACKAGE_ROOT / "splits" / f"{args.dataset}.json"),
        code={
            p.name: digest(p) for p in sorted((PACKAGE_ROOT / "star_ovcd").glob("*.py"))
        },
        versions={
            k: importlib.metadata.version(k)
            for k in ("torch", "torchvision", "timm", "numpy", "scipy", "Pillow")
        },
        queries=json.loads((PACKAGE_ROOT / "configs/queries.json").read_text()),
        labels_read=False,
    )
    p = out / "protocol.json"
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError(
            "Existing run has different inputs, code, weights or versions. Use a new output directory."
        )
    save_json(p, protocol)
    started = time.time()
    frontend = None
    features_group = None
    try:
        for i, row in enumerate(rows):
            cache = out / "cache" / f'{row["id"]}.npz'
            if cache.exists():
                continue
            if frontend is None:
                frontend = Frontend(
                    args.sam_source, args.sam_checkpoint, args.dino_checkpoint
                )
            images = pair(args.data_root, row, spec["side"])
            if args.dataset == "levir":
                group_start = (i // 8) * 8
                if features_group is None or features_group[0] != group_start:
                    pairs = [
                        pair(args.data_root, r, spec["side"])
                        for r in rows[group_start : group_start + 8]
                    ]
                    features_group = (group_start, frontend.features_group(pairs))
                f = features_group[1][i % 8]
            else:
                f = frontend.features(images)
            if second:
                q = protocol["queries"]["second"]
                raw = frontend.candidates(images, q["proposals"])
                responses = frontend.responses(images, q["groups"], second=True)
                groups = responses[0.2]
                score_maps = []
                for k, c in enumerate(spec["classes"], 1):
                    r = np.stack(
                        (np.max(np.delete(groups, k, axis=1), axis=1), groups[:, k]),
                        axis=1,
                    )
                    score_maps.append(cstf.score(raw[c], f, r)[0])
                # Native feature outputs are stored losslessly for the memory pass.
                native = f.detach().cpu().numpy()
                half = native.astype(np.float16)
                stored = (
                    half if np.array_equal(half.astype(np.float32), native) else native
                )
                save_arrays(
                    cache,
                    scores=np.stack(score_maps),
                    responses=responses[0.4],
                    features=stored,
                )
            else:
                raw = frontend.candidates(images, {"building": BUILDING_PROPOSALS})[
                    "building"
                ]
                r = frontend.responses(
                    images, BUILDING_GROUPS, native_replay=args.dataset != "s2looking"
                )[0.2]
                score, _ = cstf.score(raw, f, r)
                save_arrays(cache, scores=score[None])
            print(f'extract {i+1}/{len(rows)} {row["id"]}', flush=True)
        if frontend is not None:
            frontend.close()
            frontend = None
        features_group = None
        gc.collect()
        torch.cuda.empty_cache()
        configure()
        hist = np.zeros((len(spec["classes"]), 256), np.int64)
        for row in rows:
            a = read_arrays(out / "cache" / f'{row["id"]}.npz')
            for j, s in enumerate(a["scores"]):
                hist[j] += np.bincount(s.ravel(), minlength=256)
        cutoffs = [regularized_spec(h, 10.0)["low_u8"] for h in hist]
        save_json(
            out / "calibration.json",
            dict(
                classes=spec["classes"],
                cutoffs=cutoffs,
                histograms=hist.tolist(),
                labels_read=False,
            ),
        )
        memory = None
        if second:
            reservoir = dctv.Reservoir()
            for i, row in enumerate(rows):
                a = read_arrays(out / "cache" / f'{row["id"]}.npz')
                state = dctv.local_state(
                    a["responses"],
                    torch.from_numpy(a["features"].astype(np.float32)).cuda(),
                )
                reservoir.add(row["id"], state["bank"], state["quality"])
                if (i + 1) % 50 == 0:
                    print(f"references {i+1}/{len(rows)}", flush=True)
            bank = reservoir.finish()
            save_arrays(out / "reference_bank.npz", **bank)
            memory = {
                k: torch.from_numpy(bank[k]).cuda()
                for k in ("vectors", "labels", "sources")
            }
            del reservoir, bank, state
        predictions = {}
        for i, row in enumerate(rows):
            a = read_arrays(out / "cache" / f'{row["id"]}.npz')
            if second:
                state = dctv.local_state(
                    a["responses"],
                    torch.from_numpy(a["features"].astype(np.float32)).cuda(),
                )
                bits, _ = dctv.predict(state, memory, row["id"], a["scores"], cutoffs)
                masks = np.stack(
                    [(bits & (1 << j)) != 0 for j in range(len(spec["classes"]))]
                )
            else:
                masks = np.stack([cstf.decode(a["scores"][0], cutoffs[0])])
            for name, mask in zip(spec["classes"], masks):
                path = out / "predictions" / name / f'{row["id"]}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(path)
                predictions[path.relative_to(out).as_posix()] = digest(path)
            if (i + 1) % 50 == 0:
                print(f"decode {i+1}/{len(rows)}", flush=True)
        save_json(
            out / "prediction_freeze.json",
            dict(
                protocol_sha256=digest(out / "protocol.json"),
                predictions=predictions,
                labels_read=False,
            ),
        )
        save_json(
            out / "run_summary.json",
            dict(
                pairs=len(rows),
                seconds=time.time() - started,
                cutoffs=cutoffs,
                peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            ),
        )
        print("Prediction set complete. Run evaluate to read ground truth.", flush=True)
    finally:
        if frontend is not None:
            frontend.close()


def evaluate(args):
    from .metrics import BinaryMetrics

    spec = manifest(args.dataset)
    out = Path(args.output)
    freeze = json.loads((out / "prediction_freeze.json").read_text())
    if freeze["protocol_sha256"] != digest(out / "protocol.json"):
        raise ValueError("Run protocol changed")
    protocol = json.loads((out / "protocol.json").read_text())
    if protocol["dataset"] != args.dataset:
        raise ValueError("Wrong dataset for this run")
    if protocol["ids"] != [r["id"] for r in spec["records"]]:
        raise ValueError("Run and evaluation cohorts differ")
    if protocol["split_sha256"] != digest(
        PACKAGE_ROOT / "splits" / f"{args.dataset}.json"
    ):
        raise ValueError("Split file changed since inference")
    expected = {
        f'predictions/{c}/{r["id"]}.png'
        for r in spec["records"]
        for c in spec["classes"]
    }
    if set(freeze["predictions"]) != expected:
        raise ValueError("Frozen prediction set is incomplete or contains extra files")
    # Verify the whole prediction set before opening the first label.
    for name, h in freeze["predictions"].items():
        if digest(out / name) != h:
            raise ValueError("Prediction changed: " + name)
    metrics = {c: BinaryMetrics() for c in spec["classes"]}
    for row in spec["records"]:
        target = truth(args.data_root, row, args.dataset, spec["side"])
        for c, y in zip(spec["classes"], target):
            with Image.open(out / "predictions" / c / f'{row["id"]}.png') as im:
                p = np.asarray(im) > 0
            metrics[c].update(p, y)
    report = {c: m.compute() for c, m in metrics.items()}
    average = {
        k: float(np.mean([m[k] for m in report.values()]))
        for k in ("precision", "recall", "f1", "iou")
    }
    result = dict(
        dataset=args.dataset,
        pairs=len(spec["records"]),
        per_class=report,
        macro_average=average,
    )
    save_json(out / "results.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description="STaR-OVCD paper reproduction")
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in (("prepare", prepare), ("infer", infer), ("evaluate", evaluate)):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        s.add_argument(
            "--dataset", choices=["levir", "whu", "s2looking", "second"], required=True
        )
        s.add_argument("--data-root", required=True)
        if name != "prepare":
            s.add_argument("--output", required=True)
        if name == "infer":
            s.add_argument("--sam-source", required=True)
            s.add_argument("--sam-checkpoint", required=True)
            s.add_argument("--dino-checkpoint", required=True)
    args = p.parse_args()
    args.func(args)
