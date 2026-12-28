"""Deterministic quality augmentation and moment-balanced hard-player sampling."""

import numpy as np
import torch
from torch.nn import functional as F


def quality_identity_batch(identities, frames, difficult, *, rng, count=8, views=4):
    identities, frames, difficult = (
        np.asarray(identities),
        np.asarray(frames),
        np.asarray(difficult, bool),
    )
    if (
        identities.ndim != 1
        or identities.shape != frames.shape
        or identities.shape != difficult.shape
    ):
        raise ValueError("Identity, source moment and quality rows must align")
    groups = {i: np.flatnonzero(identities == i) for i in np.unique(identities)}
    usable = [i for i, indices in groups.items() if len(np.unique(frames[indices])) >= views]
    if count < 2 or views < 2 or len(usable) < count:
        raise ValueError("Insufficient identities or distinct source moments")
    chosen = rng.choice(usable, size=count, replace=False)
    indices, targets = [], []
    for identity in chosen:
        rows = groups[identity]
        hard = np.unique(frames[rows[difficult[rows]]])
        selected = rng.choice(hard, size=min(views // 2, len(hard)), replace=False).tolist()
        available = np.setdiff1d(np.unique(frames[rows]), selected)
        selected.extend(rng.choice(available, size=views - len(selected), replace=False).tolist())
        for moment in selected:
            options = rows[frames[rows] == moment]
            hard_options = options[difficult[options]]
            index = int(rng.choice(hard_options if len(hard_options) else options))
            indices.append(index)
            targets.append(int(identity))
    return np.asarray(indices), np.asarray(targets)


def degrade_player_crops(rgb, native_heights, *, rng):
    """Known bounded training corruption; no claim of real visibility annotations."""
    if (
        rgb.ndim != 4
        or rgb.shape[1] != 3
        or len(native_heights) != len(rgb)
        or not torch.isfinite(rgb).all()
    ):
        raise ValueError("Require finite row-aligned RGB player crops")
    if len(rgb) and (rgb.min() < 0 or rgb.max() > 1):
        raise ValueError("RGB crop values must be within [0,1]")
    result = rgb.clone()
    height, width = rgb.shape[-2:]
    corruption = []
    mean_rgb = torch.tensor([0.485, 0.456, 0.406], dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)
    for i, native in enumerate(native_heights):
        if not np.isfinite(native) or native <= 0:
            raise ValueError("Native crop height must be positive and finite")
        kind = int(rng.integers(4))
        receipt = {"reduced_detail": kind in {1, 3}, "erased_fraction": 0.0}
        if kind in {1, 3}:
            low_height = max(16, min(height, round(float(native) * rng.uniform(0.6, 1.0))))
            low_width = max(5, round(width * low_height / height))
            small = F.interpolate(
                result[i : i + 1],
                (low_height, low_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            result[i : i + 1] = F.interpolate(
                small, (height, width), mode="bilinear", align_corners=False
            )
        if kind in {2, 3}:
            erased_h = max(1, round(height * rng.uniform(0.2, 0.4)))
            erased_w = max(1, round(width * rng.uniform(0.25, 0.5)))
            top = int(rng.integers(0, height - erased_h + 1))
            left = int(rng.integers(0, width - erased_w + 1))
            result[i, :, top : top + erased_h, left : left + erased_w] = mean_rgb
            receipt["erased_fraction"] = erased_h * erased_w / (height * width)
        corruption.append(receipt)
    return result, corruption
