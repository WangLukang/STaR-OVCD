"""DCTV: local visual calibration, unlabeled references and directed state decoding."""

import math
import hashlib
import heapq
from numbers import Integral
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_opening, label, generate_binary_structure

CLASS_IDS = dict(water=1, surface=2, low_vegetation=3, tree=4, building=5, playground=6)
SHRINKAGE = 0.1


def normalize_features(features, centered):
    if (
        features.ndim != 4
        or features.shape[0] != 2
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Expected finite paired features")
    values = features.float()
    if centered:
        values = values - values.mean((0, 2, 3), keepdim=True)
    norms = values.norm(dim=1)
    valid = norms > 1e-6
    return values / norms.clamp_min(1e-6)[:, None], valid


def anchor_candidates(weights, probabilities, grid):
    pooled = F.adaptive_avg_pool2d(probabilities, grid)
    best, indices = pooled.topk(2, dim=1)
    labels = indices[:, 0]
    winners = F.one_hot(probabilities.argmax(1), 7).permute(0, 3, 1, 2).float()
    purity = F.adaptive_avg_pool2d(winners, grid).gather(1, labels[:, None])[:, 0]
    strength = F.adaptive_avg_pool2d(weights, grid).gather(1, labels[:, None])[:, 0]
    ratio = best[:, 0] / best[:, 1].clamp_min(1e-6)
    cutoff = torch.where(labels == 0, 0.3, 0.4)
    valid = (purity >= 0.75) & (ratio >= 1.5) & (strength >= cutoff)
    quality = purity * ratio.log() * strength
    return labels, quality, valid


def make_bank(normalized, anchor_labels, quality, valid_norm_mask):
    device = normalized.device
    _, channels, height, width = normalized.shape
    vectors = []
    labels = []
    dates = []
    coords = []
    for date in range(2):
        for category in range(7):
            locations = torch.nonzero(
                (anchor_labels[date] == category) & valid_norm_mask[date]
            )
            if not len(locations):
                continue
            candidate = normalized[
                date, :, locations[:, 0], locations[:, 1]
            ].T.contiguous()
            q = quality[date, locations[:, 0], locations[:, 1]]
            # Stable ordering gives the strongest SAM anchor priority on distance ties.
            order = q.argsort(descending=True, stable=True)
            candidate = candidate[order]
            locations = locations[order]
            chosen = []
            available = torch.ones(len(locations), dtype=torch.bool, device=device)
            nearest = torch.full((len(locations),), float("inf"), device=device)
            index = torch.zeros((), dtype=torch.long, device=device)
            for _ in range(min(32, len(locations))):
                chosen.append(index.clone())
                available[index] = False
                nearest = torch.minimum(
                    nearest, (1 - candidate @ candidate[index]).clamp_min(0)
                )
                index = nearest.masked_fill(~available, -float("inf")).argmax()
            selected = torch.stack(chosen)
            vectors.append(candidate[selected])
            coords.append(locations[selected])
            labels.append(
                torch.full((len(chosen),), category, device=device, dtype=torch.long)
            )
            dates.append(
                torch.full((len(chosen),), date, device=device, dtype=torch.long)
            )
    if not vectors:
        return dict(
            vectors=normalized.new_empty((0, channels)),
            labels=torch.empty(0, dtype=torch.long, device=device),
            dates=torch.empty(0, dtype=torch.long, device=device),
            coords=torch.empty((0, 2), dtype=torch.long, device=device),
        )
    return dict(
        vectors=torch.cat(vectors),
        labels=torch.cat(labels),
        dates=torch.cat(dates),
        coords=torch.cat(coords),
    )


def retrieve(normalized, bank, cross_time=False):
    _, channels, height, width = normalized.shape
    device = normalized.device
    flat = normalized.permute(0, 2, 3, 1).reshape(-1, channels)
    size = len(flat)
    scores = normalized.new_zeros((size, 7))
    valid = torch.zeros((size, 7), device=device, dtype=torch.bool)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    coordinates = torch.stack((yy, xx), -1).reshape(-1, 2).repeat(2, 1)
    dates = torch.arange(2, device=device).repeat_interleave(height * width)
    query_valid = flat.norm(dim=1) > 1e-6
    if len(bank["labels"]):
        similarities = flat @ bank["vectors"].T
        spatial = (coordinates[:, None] - bank["coords"][None]).abs().amax(-1) > 1
        if cross_time:
            spatial = spatial & (dates[:, None] != bank["dates"][None])
        for category in range(7):
            selected = bank["labels"] == category
            if int(selected.sum()) < 3:
                continue
            allowed = spatial[:, selected]
            usable = (allowed.sum(1) >= 3) & query_valid
            nearest = (
                similarities[:, selected]
                .masked_fill(~allowed, -float("inf"))
                .topk(3, dim=1)
                .values.mean(1)
            )
            scores[:, category] = torch.where(usable, nearest, 0.0)
            valid[:, category] = usable
    counts = valid.sum(1)
    mean = scores.sum(1) / counts.clamp_min(1)
    evidence = ((scores - mean[:, None]) / 0.07).clamp(-2, 2)
    evidence = torch.where(valid & (counts[:, None] >= 2), evidence, 0.0)
    per_class = {
        str(c): [
            int(((bank["labels"] == c) & (bank["dates"] == d)).sum()) for d in range(2)
        ]
        for c in range(7)
    }
    diagnostics = dict(
        bank_size=len(bank["labels"]),
        anchors_per_class_date=per_class,
        covered_queries=int((counts >= 2).sum()),
        total_queries=size,
        cross_time=cross_time,
        mean_valid_classes=float(counts.float().mean()),
        max_abs_evidence=float(evidence.abs().max()),
    )
    return (
        evidence.reshape(2, height, width, 7).permute(0, 3, 1, 2).contiguous(),
        valid.reshape(2, height, width, 7).permute(0, 3, 1, 2).contiguous(),
        diagnostics,
    )


class Reservoir:
    def __init__(self, capacity=1024):
        self.capacity = capacity
        self.heaps = [[] for _ in range(7)]

    def add(self, sid, bank, quality):
        # At most eight diverse anchors per date/class/image enter the reservoir.
        for c in range(7):
            for d in range(2):
                indices = torch.where((bank["labels"] == c) & (bank["dates"] == d))[0][
                    :8
                ]
                for i in indices.tolist():
                    y, x = bank["coords"][i].tolist()
                    key = f"{sid}:{d}:{c}:{y}:{x}"
                    rank = int.from_bytes(
                        hashlib.sha256(key.encode()).digest()[:8], "big"
                    )
                    item = (
                        -rank,
                        key,
                        bank["vectors"][i].detach().cpu().numpy().copy(),
                        int(sid),
                        float(quality[d, y, x]),
                    )
                    h = self.heaps[c]
                    if len(h) < self.capacity:
                        heapq.heappush(h, item)
                    elif rank < -h[0][0]:
                        heapq.heapreplace(h, item)

    def finish(self, per_class=128):
        vectors = []
        labels = []
        sources = []
        keys = []
        for c, h in enumerate(self.heaps):
            pool = sorted(h, key=lambda item: item[1])
            if not pool:
                continue
            v = np.stack([r[2] for r in pool]).astype(np.float32)
            quality = np.array([r[4] for r in pool])
            available = np.ones(len(pool), bool)
            nearest = np.full(len(pool), np.inf)
            index = int(quality.argmax())
            for _ in range(min(per_class, len(pool))):
                vectors.append(v[index])
                labels.append(c)
                sources.append(pool[index][3])
                keys.append(pool[index][1])
                available[index] = False
                nearest = np.minimum(nearest, np.maximum(0, 1 - v @ v[index]))
                index = int(np.where(available, nearest, -np.inf).argmax())
        if not vectors:
            raise ValueError("No confident semantic anchors in cohort")
        return dict(
            vectors=np.stack(vectors),
            labels=np.array(labels, np.int64),
            sources=np.array(sources, np.int64),
            keys=np.array(keys),
        )


def local_scores(normalized, bank):
    _, channels, h, w = normalized.shape
    flat = normalized.permute(0, 2, 3, 1).reshape(-1, channels)
    scores = normalized.new_zeros((len(flat), 7))
    valid = torch.zeros_like(scores, dtype=torch.bool)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=flat.device),
        torch.arange(w, device=flat.device),
        indexing="ij",
    )
    coords = torch.stack((yy, xx), -1).reshape(-1, 2).repeat(2, 1)
    if len(bank["labels"]):
        sim = flat @ bank["vectors"].T
        allowed = (coords[:, None] - bank["coords"][None]).abs().amax(-1) > 1
        for c in range(7):
            selected = bank["labels"] == c
            if int(selected.sum()) < 3:
                continue
            usable = (allowed[:, selected].sum(1) >= 3) & (flat.norm(dim=1) > 1e-6)
            value = (
                sim[:, selected]
                .masked_fill(~allowed[:, selected], -torch.inf)
                .topk(3, dim=1)
                .values.mean(1)
            )
            scores[:, c] = torch.where(usable, value, 0)
            valid[:, c] = usable
    return scores, valid


def evidence(scores, valid):
    counts = valid.sum(1)
    mean = scores.sum(1) / counts.clamp_min(1)
    e = ((scores - mean[:, None]) / 0.07).clamp(-2, 2)
    return torch.where(valid & (counts[:, None] >= 2), e, 0.0)


@torch.inference_mode()
def local_state(responses, features):
    weights = torch.from_numpy(responses).to(features.device).clone()
    weights[:, 0] = weights[:, 0].clamp_min(0.3)
    weights = weights.clamp_min(1e-6)
    p = weights / weights.sum(1, keepdim=True)
    logp = p.log()
    labels, quality, anchors = anchor_candidates(weights, p, features.shape[-2:])
    norm, good = normalize_features(features, False)
    bank = make_bank(norm, labels, quality, anchors & good)
    scores, valid = local_scores(norm, bank)
    e, _, diag = retrieve(norm, bank)
    reconstructed = (
        evidence(scores, valid)
        .reshape(2, *norm.shape[-2:], 7)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    if not torch.equal(e, reconstructed):
        raise ValueError("Local retrieval was not exactly reconstructed")
    return dict(
        logp=logp,
        normalized=norm,
        bank=bank,
        quality=quality,
        scores=scores,
        valid=valid,
        evidence=e,
        diagnostics=diag,
    )


@torch.inference_mode()
def fit_geometry(memory, sid):
    selected = memory["sources"] != int(sid)
    vectors = memory["vectors"][selected].double()
    labels = memory["labels"][selected]
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite memory")
    if any(int((labels == c).sum()) < 3 for c in range(7)):
        raise ValueError("Every class needs three image-disjoint anchors")
    means = torch.stack([vectors[labels == c].mean(0) for c in range(7)])
    center = means.mean(0)
    basis = means - center
    centers = basis @ basis.T
    within = []
    for c in range(7):
        residual = (vectors[labels == c] - means[c]) @ basis.T
        within.append(residual.T @ residual / (len(residual) - 1))
    covariance = torch.stack(within).mean(0)
    scale = (covariance.trace() / 7).clamp_min(1e-12)
    covariance = (1 - SHRINKAGE) * covariance + SHRINKAGE * scale * torch.eye(
        7, device=vectors.device, dtype=vectors.dtype
    )
    precision = torch.linalg.inv(covariance)
    return dict(
        means=means,
        center=center,
        basis=basis,
        centers=centers,
        precision=precision,
        covariance=covariance,
    )


@torch.inference_mode()
def geometry_evidence(features, geometry):
    if (
        features.ndim != 4
        or features.shape[0] != 2
        or not torch.isfinite(features).all()
    ):
        raise ValueError("Expected finite paired features")
    h, w = features.shape[-2:]
    flat = features.permute(0, 2, 3, 1).reshape(2, h * w, -1).double()
    z = (flat - geometry["center"]) @ geometry["basis"].T
    centers, precision = geometry["centers"], geometry["precision"]
    linear = centers @ precision
    endpoint = z @ linear.T - 0.5 * (linear * centers).sum(1)
    # Common class offset does not affect joint-state decisions.
    endpoint = endpoint - endpoint.mean(-1, keepdim=True)
    # Delta ~ N(mu_j-mu_i, 2 Sigma). This is its log-likelihood ratio
    # against the zero-displacement hypothesis; identical classes get zero.
    delta = z[1] - z[0]
    directions = centers[None, :, :] - centers[:, None, :]
    directed_precision = directions @ precision
    pair = 0.5 * torch.einsum("nd,ijd->ijn", delta, directed_precision)
    pair = pair - 0.25 * (directions * directed_precision).sum(-1)[..., None]
    endpoint = endpoint.permute(0, 2, 1).reshape(2, 7, h, w).float()
    pair = pair.reshape(7, 7, h, w).float()
    if not torch.isfinite(endpoint).all() or not torch.isfinite(pair).all():
        raise ValueError("Nonfinite geometry evidence")
    diagnostics = dict(
        endpoint_abs_mean=float(endpoint.abs().mean()),
        direction_abs_mean=float(pair.abs().mean()),
        positive_direction_fraction=float((pair > 0).float().mean()),
        covariance_condition=float(torch.linalg.cond(geometry["covariance"])),
    )
    return endpoint, pair, diagnostics


def decode_joint(scores):
    if (
        scores.ndim != 4
        or scores.shape[:2] != (7, 7)
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Expected 7x7 joint state scores")
    bits, _ = _decode(scores.reshape(49, *scores.shape[-2:]))
    return clean_bits(bits)


def validate_core(scores, cutoffs):
    if (
        not isinstance(scores, np.ndarray)
        or scores.dtype != np.uint8
        or scores.ndim != 3
        or not 1 <= scores.shape[0] <= 6
        or min(scores.shape[-2:]) < 1
    ):
        raise ValueError("Expected uint8 core scores [1..6,H,W]")
    if len(cutoffs) != len(scores) or any(
        isinstance(c, (bool, np.bool_))
        or not isinstance(c, Integral)
        or not 1 <= c <= 256
        for c in cutoffs
    ):
        raise ValueError("One integer cutoff in [1,256] required per class")


def core_evidence(scores, cutoffs, device):
    validate_core(scores, cutoffs)
    values = torch.from_numpy(scores).to(device=device, dtype=torch.float32)
    thresholds = torch.tensor(cutoffs, device=device, dtype=torch.float32)[
        :, None, None
    ]
    return ((values + 1) / (thresholds + 1)).log().clamp(-math.log(2), math.log(2))


def state_factors(g, mode="hybrid"):
    if mode not in ("hybrid", "endpoint", "event"):
        raise ValueError("Unknown coupling mechanism")
    k, height, width = g.shape
    c = k + 1
    values = torch.cat((torch.zeros_like(g[:1]), g), 0)
    ids = torch.arange(c, device=g.device)
    count = ((ids[:, None] > 0).to(g.dtype) + (ids[None, :] > 0).to(g.dtype)).clamp_min(
        1
    )
    endpoint = (values[:, None] + values[None, :]) / count[:, :, None, None]
    event = g.amax(0)[None, None].expand(c, c, height, width)
    factor = (
        endpoint
        if mode == "endpoint"
        else event if mode == "event" else 0.5 * (endpoint + event)
    )
    return (factor * (ids[:, None] != ids[None, :])[:, :, None, None]).reshape(
        c * c, height, width
    )


def _joint(logp, bias):
    c = logp.shape[1]
    scores = (logp[0, :, None] + logp[1, None, :]).reshape(c * c, *logp.shape[-2:])
    offdiag = (~torch.eye(c, dtype=torch.bool, device=logp.device)).reshape(c * c, 1, 1)
    return scores - bias * offdiag


def _decode(scores):
    side = scores.shape[-2:]
    values, indices = torch.topk(scores, 2, dim=0)
    diagonal = torch.arange(7, device=scores.device) * 8
    best_stable = scores[diagonal].argmax(0)
    tie = values[0] == values[1]
    joint = torch.where(tie, best_stable * 8, indices[0])
    start = joint // 7
    end = joint % 7
    change = start != end
    bits = torch.zeros(side, dtype=torch.uint8, device=scores.device)
    for cid in range(1, 7):
        bits |= (change & ((start == cid) | (end == cid))).to(torch.uint8) << (cid - 1)
    return bits.cpu().numpy(), dict(
        changed_pixels=int(change.sum().item()),
        exact_ties_rejected=int(tie.sum().item()),
    )


def clean_bits(bits):
    result = np.zeros_like(bits)
    cross = generate_binary_structure(2, 1)
    for cid in range(1, 7):
        mask = (bits & (1 << (cid - 1))) != 0
        opened = binary_opening(mask, structure=cross, iterations=1)
        regions, _ = label(opened, structure=cross)
        keep = np.bincount(regions.ravel()) >= 192
        keep[0] = False
        result |= keep[regions].astype(np.uint8) << (cid - 1)
    return result


@torch.inference_mode()
def predict(state, memory, sid, scores, cutoffs):
    logp = state["logp"]
    h, w = state["normalized"].shape[-2:]
    up = lambda x: F.interpolate(
        x, size=logp.shape[-2:], mode="bilinear", align_corners=False
    )
    potential = logp + up(state["evidence"])
    _, direction, diagnostics = geometry_evidence(
        state["normalized"], fit_geometry(memory, sid)
    )
    direction = up(direction.reshape(1, 49, h, w))[0]
    g = core_evidence(scores, cutoffs, logp.device)
    joint = _joint(potential, math.log(2)) + 0.5 * state_factors(g)
    joint = joint + direction
    return decode_joint(joint.reshape(7, 7, *logp.shape[-2:])), diagnostics
