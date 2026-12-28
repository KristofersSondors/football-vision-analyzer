"""Player identity metrics through the unmodified official TrackEval implementation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

from football_vision.common.schemas import Detection


def box_iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=float).reshape(-1, 4)
    second = np.asarray(second, dtype=float).reshape(-1, 4)
    intersection = np.prod(
        np.maximum(
            0,
            np.minimum(first[:, None, 2:], second[None, :, 2:])
            - np.maximum(first[:, None, :2], second[None, :, :2]),
        ),
        axis=2,
    )
    a = np.prod(first[:, 2:] - first[:, :2], axis=1)
    b = np.prod(second[:, 2:] - second[:, :2], axis=1)
    return intersection / np.maximum(a[:, None] + b[None, :] - intersection, 1e-12)


class _NumpyCompatibility:
    """Module-local legacy dtype aliases; do not modify NumPy or metric mathematics."""

    def __getattr__(self, name):
        if name == "float":
            return np.float64
        if name == "int":
            return np.int64
        return getattr(np, name)


def evaluate_identities(
    records: list[Detection],
    truth: dict[int, list[tuple[int, list[float]]]],
    frames: list[int],
    *,
    trackeval_root: Path,
) -> dict:
    if (
        not frames
        or any(type(f) is not int or f < 0 for f in frames)
        or frames != sorted(set(frames))
    ):
        raise ValueError("Evaluation frames must be unique, sorted nonnegative integers")
    root = trackeval_root.resolve()
    if not (root / "trackeval/metrics/identity.py").is_file():
        raise ValueError("Provide the official TrackEval checkout")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    modules = {
        name: importlib.import_module(f"trackeval.metrics.{name}")
        for name in ["identity", "hota", "clear"]
    }
    for module in modules.values():
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError("TrackEval import came from a different installation")
        module.np = _NumpyCompatibility()
    grouped = {frame: [] for frame in frames}
    for d in records:
        if (
            d.frame_index in grouped
            and d.label == "player"
            and d.track_id is not None
            and d.field_filter_accepted
            and d.participant_status != "off_field"
        ):
            grouped[d.frame_index].append(d)
    gt_unique = sorted({i for f in frames for i, _ in truth[f]})
    pred_unique = sorted({d.track_id for batch in grouped.values() for d in batch})
    gt_index = {i: k for k, i in enumerate(gt_unique)}
    pred_index = {i: k for k, i in enumerate(pred_unique)}
    data = {
        "gt_ids": [],
        "tracker_ids": [],
        "similarity_scores": [],
        "num_timesteps": len(frames),
        "num_gt_ids": len(gt_unique),
        "num_tracker_ids": len(pred_unique),
        "num_gt_dets": 0,
        "num_tracker_dets": 0,
    }
    for frame in frames:
        gt = truth[frame]
        predicted = grouped[frame]
        ids = [d.track_id for d in predicted]
        if len(ids) != len(set(ids)):
            raise ValueError("One ID appears more than once in a frame")
        if len({i for i, _ in gt}) != len(gt):
            raise ValueError("Duplicate ground-truth identity")
        data["gt_ids"].append(np.asarray([gt_index[i] for i, _ in gt], dtype=int))
        data["tracker_ids"].append(np.asarray([pred_index[i] for i in ids], dtype=int))
        data["similarity_scores"].append(
            box_iou_matrix(
                np.asarray([box for _, box in gt]),
                np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in predicted]),
            )
        )
        data["num_gt_dets"] += len(gt)
        data["num_tracker_dets"] += len(predicted)
    identity = (
        modules["identity"].Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}).eval_sequence(data)
    )
    hota = modules["hota"].HOTA().eval_sequence(data)
    clear = modules["clear"].CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}).eval_sequence(data)
    return {
        "IDF1": float(identity["IDF1"]),
        "IDTP": int(identity["IDTP"]),
        "IDFP": int(identity["IDFP"]),
        "IDFN": int(identity["IDFN"]),
        "HOTA": float(np.mean(hota["HOTA"])),
        "AssA": float(np.mean(hota["AssA"])),
        "DetA": float(np.mean(hota["DetA"])),
        "IDSW": int(clear["IDSW"]),
        "Frag": int(clear["Frag"]),
        "CLR_TP": int(clear["CLR_TP"]),
        "CLR_FN": int(clear["CLR_FN"]),
        "CLR_FP": int(clear["CLR_FP"]),
        "tracked_observations": data["num_tracker_dets"],
        "evaluated_frames": len(frames),
        "limits": "Official TrackEval metric functions, direct player-only box adapter. "
        "No benchmark distractor preprocessing: officials missing from labels "
        "remain unmatched predictions. Development excerpt, not final benchmark.",
    }
