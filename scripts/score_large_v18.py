"""Paired raw box and shared ByteTrack evaluation, resetting between windows."""

import json
import sys
from collections import Counter

import numpy as np
from run_large_v18 import BASE, CLIPS, OUT, ROOT, STARTS, WEIGHT, sha
from scipy.optimize import linear_sum_assignment

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import box_iou_matrix, evaluate_identities
from football_vision.tracking import ByteTrackAdapter


def raw_counts(rows, boxes):
    sim = box_iou_matrix(boxes, [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows])
    ok = sim >= 0.5
    i, j = linear_sum_assignment(-(ok * 1000 + sim))
    count = int(ok[i, j].sum())
    return Counter(tp=count, fp=len(rows) - count, fn=len(boxes) - count)


def small(m, arm, frames):
    path = BASE / "long-evaluation" / m / arm
    manifest = json.loads((path / "raw-manifest.json").read_text())
    assert sha(path / "raw.jsonl") == manifest["sha256"]
    assert (
        manifest["source_video_sha256"]
        == json.loads((BASE / "locked-plan.json").read_text())["sources"][m]["video_sha256"]
    )
    cfg = manifest["pipeline"]["detector"]
    assert [
        cfg[k]
        for k in (
            "inference_resolution",
            "tile_rows",
            "tile_columns",
            "tile_overlap_ratio",
            "threshold",
            "nms_iou_threshold",
        )
    ] == [896, 2, 3, 0.15, 0.35, 0.4]
    batches = {}
    with (path / "raw.jsonl").open(encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i in frames:
                data = json.loads(line)
                assert data["frame_index"] == i
                batches[i] = [Detection.from_dict(d) for d in data["detections"]]
    return batches


def large(m, starts):
    batches = {}
    digest = sha(WEIGHT)
    for start in starts:
        with np.load(OUT / f"{m}-{start}.npz") as cache:
            assert cache["weight"].item() == digest and np.array_equal(
                cache["frames"], np.arange(start, start + 100)
            )
            for f in cache["frames"]:
                batches[int(f)] = []
            for i, (f, x, y, r, b, conf, _) in enumerate(cache["rows"]):
                batches[int(f)].append(
                    Detection(
                        f"large-{int(f)}-{i}",
                        int(f),
                        f / 25,
                        "player",
                        float(conf),
                        BoundingBox(x, y, r, b),
                        source_class_id=1,
                    )
                )
    return batches


def supplement(trained, large_rows, radius):
    """Only add a measured person box if both flanks support its location."""

    def boxes(rows):
        return np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows]).reshape(
            -1, 4
        )

    base = {t: class_aware_nms(v, iou_threshold=0.4) for t, v in trained.items()}
    xy = {t: boxes(v) for t, v in base.items()}
    mixed = {}
    for t, rows in base.items():
        opts = class_aware_nms(
            [d for d in large_rows[t] if d.confidence >= 0.35], iou_threshold=0.4
        )
        b = boxes(opts)
        free = box_iou_matrix(b, xy[t]).max(axis=1, initial=0) < 0.24
        support = []
        for sign in (-1, 1):
            supported = np.zeros(len(b), bool)
            for k in range(1, radius + 1):
                if t + sign * k not in xy:
                    continue
                iou = box_iou_matrix(b, xy[t + sign * k])
                supported |= (iou > 0.52).sum(axis=1) == 1
            support.append(supported)
        mixed[t] = rows + [opts[i] for i in np.flatnonzero(free & support[0] & support[1])]
    return mixed


def score(m, starts):
    frames = {f for s in starts for f in range(s, s + 100)}
    config = load_config("configs/player-high-detail-day-118575.json")
    field = (
        PitchRegionFilter(config.field_filter, width=4096, height=1080) if m == "118575" else None
    )
    gt = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")["gt"].reshape(3000, 22, 6)
    assert np.all(gt[:, :, 0] == np.arange(3000)[:, None])
    raw = large(m, starts)
    arms = {
        "small_general": (small(m, "baseline", frames), 0.35),
        "small_football": (small(m, "trained", frames), 0.35),
    }
    for threshold in (0.35, 0.5, 0.65, 0.75, 0.85):
        arms[f"large_{threshold}"] = (raw, threshold)
    for radius in (1, 5):
        arms[f"hybrid_{radius}"] = (supplement(arms["small_football"][0], raw, radius), 0.35)
    results = {}
    for key, (batch, threshold) in arms.items():
        total = Counter()
        windows = []
        for start in starts:
            tracker = ByteTrackAdapter(config.tracking, frame_rate=25)
            records = []
            truth = {}
            counts = Counter()
            for f in range(start, start + 100):
                truth[f] = [(int(r[5]), r[1:5].tolist()) for r in gt[f]]
                rows = class_aware_nms(
                    [d for d in batch[f] if d.confidence >= threshold], iou_threshold=0.4
                )
                if field:
                    rows, _ = field.partition(rows)
                counts.update(raw_counts(rows, gt[f, :, 1:5]))
                records.extend(tracker.update(rows, timestamp_seconds=f / 25))
            metric = evaluate_identities(
                records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
            )
            counts.update({k: metric[k] for k in ("IDSW", "CLR_TP", "CLR_FN", "CLR_FP")})
            total.update(counts)
            windows.append(dict(start=start, **counts))
        assert total["tp"] + total["fn"] == len(frames) * 22
        result = dict(
            total,
            precision=total["tp"] / max(1, total["tp"] + total["fp"]),
            recall=total["tp"] / (len(frames) * 22),
            tracked_precision=total["CLR_TP"] / max(1, total["CLR_TP"] + total["CLR_FP"]),
            windows=windows,
        )
        print(
            m,
            key,
            round(result["precision"], 4),
            round(result["recall"], 4),
            total["fn"],
            total["fp"],
            total["IDSW"],
            total["CLR_FN"],
            round(result["tracked_precision"], 4),
            flush=True,
        )
        results[key] = result
    return results


if __name__ == "__main__":
    starts = STARTS if len(sys.argv) == 1 else STARTS[: int(sys.argv[1])]
    for m in CLIPS:
        result = score(m, starts)
        (OUT / f"{m}-{len(starts)}-scores.json").write_text(json.dumps(result, indent=2))
