"""Actual measured-only player MOT comparison, sharing source-aligned OSNet vectors.

No gallery/ground-truth IDs enter tracker state. The reserved final game is not opened.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_player_motion_candidates import (
    BASE,
    LABELS,
    ROOT,
    SOURCES,
    VIDEO,
    gates,
    load_batches,
)
from run_player_reid_head_pilot import WEIGHTS, load_backend

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.boxmot_reid import LearnedReIDTracker
from football_vision.tracking.motion_candidates import MotionCandidateTracker

OUT = BASE / "runtime-memory-v1"
ARMS = ["bytetrack", "cbiou-small", "botsort-motion", "osnet-ema", "clean-centroid", "clean-top3"]


def prepare_observations(raw, config, *, field_filter):
    result = class_aware_nms(raw, iou_threshold=config.detector.nms_iou_threshold)
    if field_filter is not None:
        result, _ = field_filter.partition(result)
    return [replace(d, field_filter_accepted=True) for d in result]


def run_arm(batches, embeddings, config, arm):
    if arm == "bytetrack":
        tracker = ByteTrackAdapter(config.tracking, frame_rate=25)
    elif arm == "cbiou-small":
        tracker = MotionCandidateTracker(config.tracking, frame_rate=25)
    else:
        tracker = LearnedReIDTracker(
            dependency_root=ROOT / "outputs/dependencies",
            weights=WEIGHTS,
            with_reid=arm != "botsort-motion",
            memory_mode={"clean-centroid": "centroid", "clean-top3": "topk"}.get(arm),
        )
    result = []
    started = time.perf_counter()
    for frame, batch in sorted(batches.items()):
        if isinstance(tracker, LearnedReIDTracker):
            rows = tracker.update(
                batch,
                frame=None,
                timestamp_seconds=frame / 25,
                embeddings=None if arm == "botsort-motion" else embeddings[frame],
            )
        else:
            rows = tracker.update(batch, timestamp_seconds=frame / 25)
        sources = {d.detection_id: d for d in batch}
        identities = [d.track_id for d in rows if d.track_id is not None]
        if len(identities) != len(set(identities)):
            raise ValueError("Repeated player ID in a frame")
        for d in rows:
            if replace(d, track_id=sources[d.detection_id].track_id) != sources[d.detection_id]:
                raise ValueError("Tracker altered a measured source beyond its ID")
        result.extend(rows)
    runtime = {
        "association_seconds": time.perf_counter() - started,
        "detector_and_encoder_time_included": False,
        "clean_bank_observations": getattr(tracker, "clean_memory_observations", 0),
        "memory_cost_rows": getattr(getattr(tracker, "_tracker", None), "memory_cost_rows", 0),
        "memory_allowed_pairs": getattr(
            getattr(tracker, "_tracker", None), "memory_candidate_pairs", 0
        ),
    }
    return result, runtime


def main():
    OUT.mkdir(exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    sources = {
        k: {
            "raw": str(path),
            "video": str(VIDEO),
            "labels": str(LABELS),
            "start": start,
            "stop": start + 250,
            "field_filter": "night-manual-polygon",
        }
        for k, (path, start) in SOURCES.items()
    }
    sources["exposed-2250"] = {
        "raw": str(BASE / "motion-fresh-window-v1/raw-detections.jsonl"),
        "video": str(VIDEO),
        "labels": str(LABELS),
        "start": 2250,
        "stop": 2500,
        "field_filter": "night-manual-polygon",
    }
    corpus = ROOT / "data/external/player-identities/soccertrack-multimatch-v1/118575"
    day_manifest = json.loads((corpus / "alignment/manifest.json").read_text())
    sources["day-validation-118575"] = {
        "raw": None,
        "video": day_manifest["video"],
        "labels": day_manifest["labels"],
        "start": 1500,
        "stop": 1750,
        "field_filter": "none-unfiltered-person-control",
    }
    plan = {
        "sources": sources,
        "arms": ARMS,
        "pipeline": config.to_dict(),
        "memory": {
            "capacity": 32,
            "top_k": 3,
            "spacing_seconds": 0.5,
            "minimum_support": 3,
            "minimum_height": 28,
            "maximum_other_person_ioa": 0.25,
            "minimum_confidence": 0.35,
        },
        "comparison": "Clean-centroid and clean-top3 share admission, spacing and lifecycle. "
        "Only their stored-view aggregation differs. Unconfirmed and weak stages "
        "are unchanged. First-pass geometric/appearance gates and confidence fusion unchanged.",
        "order": "Application order: NMS then field filter then tracking",
        "selection": "For each clip: IDF1/HOTA nondecreasing, IDSW no increase vs selected ByteTrack, "
        "matched coverage >=99%, unmatched people <=105%; sum IDF1 gain >=0.01 "
        "or summed IDSW <=90%. Memory candidate must actually exercise the bank. "
        "Highest summed IDF1 passing these gates is eligible for a fresh time check, not auto-deployment.",
        "fresh_time_if_candidate_passes": [750, 1000],
        "weights_sha256": sha256_file(WEIGHTS),
        "raw_sha256": {k: sha256_file(Path(s["raw"])) for k, s in sources.items() if s["raw"]},
        "source_sha256": {
            p.name: sha256_file(p)
            for p in [
                Path(__file__),
                ROOT / "src/football_vision/tracking/boxmot_reid.py",
                ROOT / "src/football_vision/tracking/boxmot_memory.py",
                ROOT / "src/football_vision/tracking/appearance_memory.py",
            ]
        },
        "limits": "Five exposed clips of training match 117092, one new-time validation excerpt of "
        "118575. Final match 118577 unopened. Day control deliberately has no pitch calibration; "
        "all arms receive identical unfiltered people and unmatched counts include staff/referees. "
        "This experiment does not implement day pitch/staff rejection. Cached neural vectors "
        "come only from actual detector boxes; no GT IDs or future observations prime memory. "
        "BoxMOT is optional AGPL research integration. No training or global runtime changes.",
    }
    (OUT / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    torch.set_num_threads(4)
    encoder = load_backend()
    detector = None
    report = {"clips": {}}
    for name, spec in sources.items():
        folder = OUT / name
        inputs = folder / "inputs"
        inputs.mkdir(parents=True)
        capture = cv2.VideoCapture(spec["video"])
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Source video timing differs")
        width, height = int(capture.get(3)), int(capture.get(4))
        field_filter = (
            PitchRegionFilter(config.field_filter, width=width, height=height)
            if spec["field_filter"] == "night-manual-polygon"
            else None
        )
        raw_batches = load_batches(Path(spec["raw"])) if spec["raw"] else None
        if raw_batches is None and detector is None:
            detector = RFDETRDetector(config.detector)
        capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
        batches, features, neural_seconds = {}, {}, 0.0
        try:
            with (
                (inputs / "detections.jsonl").open("x") as stream,
                (inputs / "raw-detections.jsonl").open("x") as raw_file,
            ):
                for frame in range(spec["start"], spec["stop"]):
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Missing/misaligned frame")
                    raw = (
                        raw_batches[frame]
                        if raw_batches is not None
                        else detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                    )
                    raw_file.write(
                        json.dumps({"frame_index": frame, "detections": [d.to_dict() for d in raw]})
                        + "\n"
                    )
                    batch = prepare_observations(raw, config, field_filter=field_filter)
                    boxes = np.asarray(
                        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                    ).reshape(-1, 4)
                    started = time.perf_counter()
                    vectors = (
                        encoder.get_features(boxes, image).astype(np.float32)
                        if batch
                        else np.empty((0, 512), np.float32)
                    )
                    neural_seconds += time.perf_counter() - started
                    if vectors.shape != (len(batch), 512) or not np.isfinite(vectors).all():
                        raise ValueError("Unexpected source-aligned descriptor shape")
                    features[frame], batches[frame] = vectors, batch
                    stream.write(
                        json.dumps(
                            {"frame_index": frame, "detections": [d.to_dict() for d in batch]}
                        )
                        + "\n"
                    )
                    if (frame - spec["start"]) % 50 == 0:
                        print(
                            f"Preparing real source embeddings: {name} {frame - spec['start']}/250",
                            flush=True,
                        )
        finally:
            capture.release()
        np.savez_compressed(inputs / "embeddings.npz", **{str(f): v for f, v in features.items()})
        (inputs / "manifest.json").write_text(
            json.dumps(
                {
                    "video_sha256": sha256_file(Path(spec["video"])),
                    "labels_sha256": sha256_file(Path(spec["labels"])),
                    "input_observation_sha256": sha256_file(inputs / "detections.jsonl"),
                    "embedding_sha256": sha256_file(inputs / "embeddings.npz"),
                    "encoder_seconds": neural_seconds,
                    "observations": sum(len(v) for v in batches.values()),
                    "embedding_alignment": "One vector per serialized source detection, in exact per-frame row order",
                },
                indent=2,
            )
        )
        gt = np.loadtxt(spec["labels"], delimiter=",")
        frames = list(range(spec["start"], spec["stop"]))
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in frames
        }
        metrics = {}
        for arm in ARMS:
            rows, runtime = run_arm(batches, features, config, arm)
            target = folder / arm
            target.mkdir()
            (target / "detections.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
            metrics[arm] = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            metrics[arm]["runtime"] = runtime
            print(
                name,
                arm,
                {k: metrics[arm][k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        for arm in ARMS:
            metrics[arm]["vs_selected_bytetrack"] = gates(metrics["bytetrack"], metrics[arm])
            metrics[arm]["vs_ema"] = gates(metrics["osnet-ema"], metrics[arm])
        report["clips"][name] = metrics
        (OUT / "progress.json").write_text(json.dumps(report, indent=2))
    passing = []
    for arm in ["clean-centroid", "clean-top3"]:
        clips = list(report["clips"].values())
        safe = all(all(c[arm]["vs_selected_bytetrack"].values()) for c in clips)
        gain = sum(c[arm]["IDF1"] - c["bytetrack"]["IDF1"] for c in clips) >= 0.01
        fewer = sum(c[arm]["IDSW"] for c in clips) <= 0.9 * sum(
            c["bytetrack"]["IDSW"] for c in clips
        )
        exercised = sum(c[arm]["runtime"]["memory_cost_rows"] for c in clips) > 0
        if safe and (gain or fewer) and exercised:
            passing.append(arm)
    report["selected_for_fresh_check"] = max(
        sorted(passing),
        key=lambda a: sum(c[a]["IDF1"] for c in report["clips"].values()),
        default=None,
    )
    report["runtime_default_changed"] = False
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print("SELECTED FOR FRESH CHECK:", report["selected_for_fresh_check"], flush=True)


if __name__ == "__main__":
    main()
