"""Benchmark adapters. Inference reads images only; labels are opened by evaluation."""

import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def manifest(dataset):
    return json.loads((PACKAGE_ROOT / "splits" / f"{dataset}.json").read_text())


def crop(image, box):
    if box is None:
        return image
    x, y, w, h = box
    if min(x, y) < 0 or x + w > image.width or y + h > image.height:
        raise ValueError("Crop falls outside source raster")
    return image.crop((x, y, x + w, y + h))


def pair(root, row, side):
    images = []
    for filename in row["images"]:
        with Image.open(Path(root) / filename) as source:
            im = crop(source, row.get("crop")).convert("RGB")
            if im.size != (side, side):
                raise ValueError(f"Expected native {side}x{side}: {filename}")
            images.append(im.copy())
    return images


PALETTE = np.array(
    [
        [255, 255, 255],
        [0, 0, 255],
        [128, 128, 128],
        [0, 128, 0],
        [0, 255, 0],
        [128, 0, 0],
        [255, 0, 0],
    ],
    np.uint8,
)


def semantic_labels(value):
    if value.ndim == 2:
        if not np.isin(value, np.arange(7)).all():
            raise ValueError("SECOND gray labels must be 0..6")
        return value.astype(np.uint8)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError("Expected RGB or gray SECOND labels")
    matches = (value[:, :, None, :] == PALETTE[None, None, :, :]).all(-1)
    if not matches.any(-1).all():
        raise ValueError("Unknown SECOND RGB label color")
    return matches.argmax(-1).astype(np.uint8)


@lru_cache(maxsize=1)
def _large_label(path):
    """Decode the WHU test raster once, only when evaluation requests it."""
    limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            value = np.asarray(im).copy()
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    value.setflags(write=False)
    return value


def truth(root, row, dataset, side):
    root = Path(root)
    if dataset == "second":
        labels = []
        for name in row["labels"]:
            with Image.open(root / name) as im:
                labels.append(semantic_labels(np.asarray(im)))
        masks = np.stack([(labels[0] == c) ^ (labels[1] == c) for c in range(1, 7)])
    elif dataset == "s2looking":
        combined = root / "label" / f'{row["id"]}.png'
        if combined.exists():
            with Image.open(combined) as im:
                masks = (np.asarray(im.convert("L")) >= 128)[None]
        else:
            arrays = []
            for name in row["labels"]:
                with Image.open(root / name) as im:
                    arrays.append(np.asarray(im.convert("L")) >= 128)
            masks = (arrays[0] | arrays[1])[None]
    elif dataset == "whu":
        a = _large_label(str((root / row["label"]).resolve()))
        x, y, w, h = row["label_crop"]
        a = a[y : y + h, x : x + w]
        masks = (a if a.dtype == bool else a >= 128)[None]
    else:
        # WHU is a large 1-bit raster; the exact edge crops are in the split file.
        limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(root / row["label"]) as im:
                a = np.asarray(crop(im, row.get("label_crop")))
        finally:
            Image.MAX_IMAGE_PIXELS = limit
        masks = (a if a.dtype == bool else a >= 128)[None]
    if masks.shape[-2:] != (side, side):
        raise ValueError("Label and prediction geometry differ")
    return masks
