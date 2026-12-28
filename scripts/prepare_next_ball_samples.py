"""Scout unused video moments and build separate, unreviewed training-candidate batches."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.ingestion import probe_video
from football_vision.training import prelabel_annotation_batch, prepare_annotation_batch
from football_vision.training.dataset import annotation_frame_selections
from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/sample-round-20260910"
REGISTRY = ROOT / "data/annotations/multimatch-hard-crops-v2/training-splits.json"
SOURCES = {
    "soccertrack": {
        "path": ROOT / "data/external/soccertrack-v2/117092-mot/117092.mp4",
        "sha256": "a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44",
        "match": "soccertrack-117092",
        "scout": [30, 60, 90, 120, 150, 210],
    },
    "france": {
        "path": Path(
            r"data/local\tactical-match.mp4"
        ),
        "sha256": "c93ce8318ce9c12d59595f06ccadce8f321210dc56beb8c4cb4888b16f16f273",
        "match": "france-v-united-states-2019-wwc",
        "scout": [1200, 2100, 3300, 4500, 5100, 5700],
    },
}


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)


def existing_times(source):
    registry = json.loads(REGISTRY.read_text())
    times, paths = [], []
    matching = [
        b
        for b in registry["splits"]["train"]["batches"]
        if b.get("parent_source_sha256") == source["sha256"]
        or b.get("source_sha256") == source["sha256"]
    ]
    if not matching:
        raise ValueError("Expected an existing training-match assignment")
    match_ids = {b["source_match_id"] for b in matching}
    if len(match_ids) != 1:
        raise ValueError("Inconsistent match assignment")
    source["match"] = next(iter(match_ids))
    for record in matching:
        path = ROOT / record["batch_dir"] / "annotations.reviewed.coco.json"
        data = json.loads(path.read_text())
        times.extend(i["source_timestamp_seconds"] for i in data["images"])
        paths.append({"path": str(path), "sha256": sha256_file(path)})
    return times, paths


def scout():
    OUT.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, source in SOURCES.items():
        if sha256_file(source["path"]) != source["sha256"]:
            raise ValueError("Source hash changed")
        times, paths = existing_times(source)
        cap = cv2.VideoCapture(str(source["path"]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        panels = []
        try:
            for timestamp in source["scout"]:
                if timestamp + 4 >= duration or any(abs(timestamp - t) < 6 for t in times):
                    raise ValueError("Scout segment overlaps training or exceeds video")
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps))
                ok, pixels = cap.read()
                if not ok:
                    raise ValueError("Scout decode failed")
                cv2.imwrite(str(OUT / f"{name}-{timestamp}.jpg"), pixels)
                panel = cv2.resize(pixels, (960, 480 if name == "soccertrack" else 540))
                panel = cv2.copyMakeBorder(panel, 35, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(
                    panel, f"{name} | source {timestamp}s", (12, 24), 0, 0.65, (255, 255, 255), 1
                )
                panels.append(panel)
            for start in (0, 3):
                cv2.imwrite(
                    str(OUT / f"{name}-scout-{start // 3 + 1}.jpg"),
                    np.vstack(panels[start : start + 3]),
                )
        finally:
            cap.release()
        summary[name] = {
            "source": str(source["path"]),
            "source_sha256": source["sha256"],
            "source_match_id": source["match"],
            "fps": fps,
            "duration": duration,
            "compared_training_labels": paths,
            "scout_seconds": source["scout"],
        }
    save(OUT / "scout.json", summary)
    print("Scouting sheets ready", flush=True)


def build(name, starts, resume=False):
    source = SOURCES[name]
    times, paths = existing_times(source)
    if len(starts) != 4 or len(set(starts)) != 4:
        raise ValueError("Exactly four distinct three-second bursts required")
    for start in starts:
        if any(start - 2 <= t < start + 5 for t in times):
            raise ValueError("Selected burst overlaps existing training frames plus buffer")
    batch = ROOT / f"data/annotations/ball-next-{name}-20260910"
    plan_path = OUT / f"{name}-sampling-plan.json"
    plan = {
        "schema_version": "1.0",
        "source_match_id": source["match"],
        "source_sha256": source["sha256"],
        "segments": [
            {
                "id": f"new-context-{start}",
                "start_seconds": start,
                "end_seconds": start + 3,
                "interval_seconds": 0.25,
                "reason": "Unused training-match moment; inspect tiny balls, player contact and distractors with neighbouring frames. Not independently held-out.",
            }
            for start in starts
        ],
    }
    if resume:
        if json.loads(plan_path.read_text()) != plan or (batch / "review-state.json").exists():
            raise ValueError("Cannot resume a changed or already reviewed batch")
        existing = json.loads((batch / "annotations.coco.json").read_text())
        if (
            existing["info"]["source_sha256"] != source["sha256"]
            or existing["info"]["annotation_status"] != "unreviewed"
            or existing["info"]["sampling_plan_sha256"] != sha256_file(plan_path)
        ):
            raise ValueError("Resume requires the unchanged unreviewed sampling batch")
    else:
        save(plan_path, plan)
        prepare_annotation_batch(source["path"], batch, task="ball", sampling_plan=plan_path)
    config = load_config(ROOT / "configs/chelsea-trained-ball-v3-validation.json").ball_detector
    config = replace(
        config,
        checkpoint_path=str(ROOT / config.checkpoint_path),
        tiled_class_ids=[0],
        tile_rows=4 if name == "soccertrack" else 2,
        tile_columns=8 if name == "soccertrack" else 2,
        tile_overlap_ratio=0.15,
    )
    current = json.loads((batch / "annotations.coco.json").read_text())
    if not current["annotations"]:
        prelabel_annotation_batch(
            batch, threshold=0.15, detector_config=config, maximum_proposals_per_image=4
        )
    elif not resume or current["info"].get("prelabel_detector", {}).get(
        "checkpoint_sha256"
    ) != sha256_file(Path(config.checkpoint_path)):
        raise ValueError("Cannot reuse proposals from a different model")
    data = json.loads((batch / "annotations.coco.json").read_text())
    metadata = probe_video(source["path"])
    expected = annotation_frame_selections(
        frame_count=metadata.frame_count, fps=metadata.fps, sampling_plan=plan
    )
    if [i["source_frame_index"] for i in data["images"]] != [i["frame_index"] for i in expected]:
        raise ValueError("Extracted frame indices differ from the sampling plan")
    save(
        batch / "sampling-audit.json",
        {
            "source_match_id": source["match"],
            "assigned_split": "train_candidate_pending_review",
            "new_match": False,
            "human_reviewed": False,
            "training_export_permitted": False,
            "source_sha256": source["sha256"],
            "compared_training_labels": paths,
            "minimum_existing_frame_buffer_seconds": 2,
            "test_data_read": False,
            "images": len(data["images"]),
            "proposals": len(data["annotations"]),
            "note": "No proposal means unknown, not absent. Select only the active match ball. Four proposals are suggestions, never ground truth.",
        },
    )
    print(
        name,
        len(data["images"]),
        "frames",
        len(data["annotations"]),
        "unreviewed proposals",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scout", "build"])
    parser.add_argument("--source", choices=list(SOURCES))
    parser.add_argument("--starts", type=int, nargs=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "scout":
        scout()
    elif args.source and args.starts:
        build(args.source, args.starts, args.resume)
    else:
        parser.error("build requires --source and four --starts")
