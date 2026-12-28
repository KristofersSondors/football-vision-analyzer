"""Prepare 200 separate draft-review frames without altering existing review sessions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from prepare_next_ball_samples import SOURCES, existing_times

from football_vision.common.config import load_config
from football_vision.ingestion import probe_video
from football_vision.training import prelabel_annotation_batch, prepare_annotation_batch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/assistant-200-20260910"
STARTS = {"france": [1200, 2100, 4500, 5700], "soccertrack": [60, 90, 120, 210]}


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def build(name):
    OUT.mkdir(parents=True, exist_ok=True)
    source = SOURCES[name]
    times, _ = existing_times(source)
    metadata = probe_video(source["path"])
    step = round(0.25 * metadata.fps)
    indices = [round(start * metadata.fps) + i * step for start in STARTS[name] for i in range(25)]
    if any(abs(index / metadata.fps - t) < 2 for index in indices for t in times):
        raise ValueError("Overlap with existing training data")
    plan = {
        "schema_version": "1.0",
        "source_match_id": source["match"],
        "source_sha256": source["sha256"],
        "timestamps": [
            {
                "id": f"frame-{n}",
                "timestamp_seconds": n / metadata.fps,
                "reason": "Assistant visual review sequence; training candidate only",
            }
            for n in indices
        ],
    }
    plan_path = OUT / f"{name}-plan-v2.json"
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    write(plan_path, plan)
    prepare_annotation_batch(source["path"], batch, task="ball", sampling_plan=plan_path)
    cfg = load_config(ROOT / "configs/chelsea-trained-ball-v3-validation.json").ball_detector
    cfg = replace(
        cfg,
        checkpoint_path=str(ROOT / cfg.checkpoint_path),
        tiled_class_ids=[0],
        tile_rows=4 if name == "soccertrack" else 2,
        tile_columns=8 if name == "soccertrack" else 2,
        tile_overlap_ratio=0.15,
    )
    prelabel_annotation_batch(
        batch, threshold=0.15, detector_config=cfg, maximum_proposals_per_image=4
    )
    print(name, "100 frames ready for visual inspection", flush=True)


def sheets(name):
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    data = json.loads((batch / "annotations.coco.json").read_text())
    assert len(data["images"]) == 100
    for scene in range(4):
        panels = []
        for k in (0, 6, 12, 18, 24):
            item = data["images"][scene * 25 + k]
            pixels = cv2.imread(str(batch / "images" / item["file_name"]))
            # Whole frame overview; crop inspection is a separate visual pass.
            panel = cv2.resize(pixels, (1280, 640 if name == "soccertrack" else 720))
            panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(
                panel,
                f"{name} ID {item['id']} source frame {item['source_frame_index']}",
                (10, 22),
                0,
                0.65,
                (255, 255, 255),
                1,
            )
            panels.append(panel)
        cv2.imwrite(str(OUT / f"{name}-scene-{scene + 1}.jpg"), np.vstack(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["build", "sheets"])
    p.add_argument("source", choices=list(SOURCES))
    a = p.parse_args()
    (build if a.mode == "build" else sheets)(a.source)
