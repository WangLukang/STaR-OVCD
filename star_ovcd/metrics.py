"""Full-dataset binary confusion counts; scores are percentages."""

import numpy as np


def _numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def decode_label(label, dataset):
    """Validate benchmark storage encoding before converting evaluation labels."""
    a = _numpy(label)
    allowed = [0, 156, 254, 255] if dataset.upper().startswith("LEVIR") else [0, 255]
    if not np.isin(a, allowed).all():
        raise ValueError(f"Invalid {dataset} label encoding: {np.unique(a).tolist()}")
    return a >= 128


class BinaryMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, label):
        p, y = _numpy(pred), _numpy(label)
        if p.shape != y.shape:
            raise ValueError(f"Shape mismatch: {p.shape} != {y.shape}")
        if not np.isin(p, [0, 1]).all() or not np.isin(y, [0, 1]).all():
            raise ValueError(
                "Metrics require binary predictions and decoded binary labels"
            )
        p, y = p.astype(bool), y.astype(bool)
        self.tp += int(np.count_nonzero(p & y))
        self.fp += int(np.count_nonzero(p & ~y))
        self.fn += int(np.count_nonzero(~p & y))
        self.tn += int(np.count_nonzero(~p & ~y))

    def compute(self):
        def ratio(n, d):
            return 100.0 * n / d if d else 0.0

        return dict(
            tp=self.tp,
            fp=self.fp,
            fn=self.fn,
            tn=self.tn,
            precision=ratio(self.tp, self.tp + self.fp),
            recall=ratio(self.tp, self.tp + self.fn),
            f1=ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            iou=ratio(self.tp, self.tp + self.fp + self.fn),
        )
