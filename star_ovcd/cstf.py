"""Frozen CSTF operations used in the paper; no learned task parameters."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label, binary_opening, generate_binary_structure

MAX_OBJECTS = 96  # Internal pooled-distance chunk bound; candidate sets are uncapped.


def candidates(raw, confidence, instance_cap, final_cap, cc):
    """Same stable area order and .85 IoU suppression, with explicit optional caps."""
    if len(raw) != 2 or any(len(d) != 4 for d in raw):
        raise ValueError("Expected 2 dates x 4 prompts")
    if confidence not in (0.1, 0.2, 0.3) or cc not in (None, 0.2, 0.3, 0.4):
        raise ValueError("Unplanned threshold")
    for cap in (instance_cap, final_cap):
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("Invalid cap")
    shape = raw[0][0]["semantics"].shape
    proposed = []
    counts = []
    cc_counts = []
    for date in raw:
        m = np.concatenate([p["instances"] for p in date])
        scores = np.concatenate([p["scores"] for p in date])
        keep = scores > np.float32(confidence)
        m = m[keep]
        scores = scores[keep]
        available = len(m)
        order = np.argsort(scores)[::-1]
        if instance_cap is not None:
            order = order[:instance_cap]
        m = m[order]
        counts.append(
            dict(eligible=available, retained=len(m), discarded=available - len(m))
        )
        proposed.extend(x.astype(bool) for x in m if int(x.sum()) >= 20)
    # Temporal instances precede all semantic components, matching legacy ties.
    for date in raw:
        if cc is None:
            cc_counts.append(0)
            continue
        semantics = np.stack([p["semantics"] for p in date]).astype(np.float32) / 255.0
        presence = np.array([p["presence"] for p in date], np.float16).astype(
            np.float32
        )
        probability = (semantics * presence[:, None, None]).max(0)
        lab, n = label(probability >= cc)
        areas = np.bincount(lab.ravel())
        ids = [j for j in range(1, n + 1) if areas[j] >= 20]
        cc_counts.append(len(ids))
        proposed.extend(lab == j for j in ids)
    ranked = sorted(proposed, key=lambda m: int(m.sum()), reverse=True)
    retained = []
    geometry = []
    for m in ranked:
        area = int(m.sum())
        ys, xs = np.where(m)
        box = (int(ys.min()), int(ys.max() + 1), int(xs.min()), int(xs.max() + 1))
        duplicate = False
        for old, (old_area, old_box) in zip(retained, geometry):
            if min(area, old_area) / max(area, old_area) < 0.85:
                continue
            y0 = max(box[0], old_box[0])
            y1 = min(box[1], old_box[1])
            x0 = max(box[2], old_box[2])
            x1 = min(box[3], old_box[3])
            if y0 >= y1 or x0 >= x1:
                continue
            intersection = int(np.count_nonzero(m[y0:y1, x0:x1] & old[y0:y1, x0:x1]))
            if intersection / (area + old_area - intersection) >= 0.85:
                duplicate = True
                break
        if not duplicate:
            retained.append(m)
            geometry.append((area, box))
    unique = len(retained)
    if final_cap is not None:
        retained = retained[:final_cap]
    union = np.zeros(shape, bool)
    for m in retained:
        union |= m
    return retained, dict(
        instance_dates=counts,
        semantic_components=cc_counts,
        unique_before_final_cap=unique,
        retained=len(retained),
        discarded_by_final_cap=unique - len(retained),
        union_pixels=int(union.sum()),
    )


def pooled_distances(features, masks):
    # Chunking bounds CPU memory; the legacy visual API rejects >96 objects.
    if not masks:
        return np.empty(0, np.float32)
    return np.concatenate(
        [
            visual_readouts(features, masks[i : i + 32])[0]
            for i in range(0, len(masks), 32)
        ]
    )


def render(masks, pooled, responses, theta):
    p = np.asarray(pooled)
    if (
        p.dtype != np.float32
        or p.shape != (len(masks),)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid pooled visual evidence")
    t = transition(responses, theta)
    score = np.zeros(t.shape, np.float64)
    for m, v in zip(masks, np.clip(p.astype(np.float64) / 0.20, 0, 1)):
        if m.dtype != bool or m.shape != t.shape:
            raise ValueError("Invalid candidate mask")
        score[m] = np.maximum(score[m], np.sqrt(v * t[m]))
    return np.rint(255 * np.clip(score, 0, 1)).astype(np.uint8)


@torch.inference_mode()
def visual_readouts(features, masks):
    x = features.detach().float().cpu()
    if (
        x.ndim != 4
        or x.shape[:2] != (2, 1024)
        or x.shape[2] != x.shape[3]
        or x.shape[2] * 16 not in (256, 512, 1024)
        or not torch.isfinite(x).all()
        or (x.square().sum(1) <= 0).any()
    ):
        raise ValueError("Invalid native raw DINO features")
    side = x.shape[2] * 16
    masks = _masks(masks, (side, side))
    raw = (1 - F.cosine_similarity(x[0], x[1], dim=0, eps=1e-8)).clamp_min(0)
    dense = (
        F.interpolate(
            (raw / 0.20).clamp(0, 1)[None, None],
            size=(side, side),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        .numpy()
        .copy()
    )
    if not masks:
        return np.empty(0, np.float32), dense
    weights = F.interpolate(
        torch.from_numpy(np.stack(masks).astype(np.float32))[:, None],
        size=x.shape[-2:],
        mode="area",
    )[:, 0]
    normalizer = weights.sum((-2, -1)).clamp_min(1e-3)
    a = torch.einsum("nhw,chw->nc", weights, x[0]) / normalizer[:, None]
    b = torch.einsum("nhw,chw->nc", weights, x[1]) / normalizer[:, None]
    pooled = (1 - F.cosine_similarity(a, b, dim=1, eps=1e-8)).clamp(0, 1)
    return pooled.numpy().copy(), dense


def _masks(masks, shape):
    if not isinstance(masks, (list, tuple)) or len(masks) > MAX_OBJECTS:
        raise ValueError("Candidates must be a list or tuple of at most 96 masks")
    checked = []
    for item in masks:
        mask = np.asarray(item)
        if mask.dtype != np.bool_ or mask.shape != shape or not mask.any():
            raise ValueError(
                "Candidates must be nonempty bool masks on the native image grid"
            )
        checked.append(mask)
    return checked


def transition(response, theta):
    """The existing A② calibrated field, excluding unused alternate A fields."""
    r = np.asarray(response, dtype=np.float64)
    if (
        r.ndim != 4
        or r.shape[:2] != (2, 2)
        or not np.isfinite(r).all()
        or (r < 0).any()
        or (r > 1).any()
        or not 0 < theta <= 1
    ):
        raise ValueError("Invalid semantic field")
    foreground, background = r[:, 1], r[:, 0]
    reference = np.maximum(background, theta)
    positive = np.maximum(foreground - reference, 0)
    negative = np.maximum(reference - foreground, 0)
    pos = np.divide(
        positive, 1 - reference, out=np.zeros_like(positive), where=reference < 1
    )
    neg = negative / reference
    return np.clip(np.maximum(np.sqrt(neg[0] * pos[1]), np.sqrt(pos[0] * neg[1])), 0, 1)


def visual_map(masks, pooled, side):
    if (
        pooled.dtype != np.float32
        or pooled.shape != (len(masks),)
        or not np.isfinite(pooled).all()
    ):
        raise ValueError("Invalid pooled distances")
    result = np.zeros((side, side), np.float64)
    for mask, value in zip(masks, np.clip(pooled.astype(np.float64) / 0.20, 0, 1)):
        result[mask] = np.maximum(result[mask], value)
    return result


def score(raw, features, responses):
    masks, diagnostics = candidates(raw, 0.30, None, None, None)
    pooled = pooled_distances(features, masks)
    return render(masks, pooled, responses, 0.30), diagnostics


def cleanup(mask):
    cross = generate_binary_structure(2, 1)
    opened = binary_opening(mask, structure=cross, iterations=1)
    regions, _ = label(opened, structure=cross)
    keep = np.bincount(regions.ravel()) >= 192
    keep[0] = False
    return keep[regions]


def decode(score, cutoff):
    if score.dtype != np.uint8 or not 1 <= int(cutoff) <= 256:
        raise ValueError("Expected uint8 scores and an inclusive cutoff in [1, 256]")
    return cleanup(score >= int(cutoff))
