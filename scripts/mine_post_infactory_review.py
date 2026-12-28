"""Mine unused train-source frames; inference remains an unapproved suggestion."""

from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection.factory import create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/infactory-reviewed-160-v1/failure-mining"
TARGET = ROOT / "data/annotations/post-infactory-hardcases-150-v1"
REGISTRY = ROOT / "data/annotations/infactory-reviewed-160-v1/training-splits.json"
CHECKPOINT = (
    ROOT / "models/checkpoints/rfdetr-small-infactory-reviewed-160-v1/checkpoint_best_total.pth"
)
GROUPS = {
    "amateur": [f"review-1000-20260928/amateur-{i:02d}" for i in range(2, 6)],
    "france": [f"review-1000-20260928/france-{i:02d}" for i in range(1, 6)],
    "soccertrack": ["ball-fresh-soccertrack-100-v1", "soccertrack-ball-boot-correction-v1"],
}


def main():
    if TARGET.exists():
        raise FileExistsError("Preserve the existing review batch")
    OUT.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text())
    train_sources = {}
    forbidden = set()
    for split, entry in registry["splits"].items():
        for r in entry["batches"]:
            for h in (r["source_sha256"], r.get("parent_source_sha256")):
                if h:
                    if split == "train":
                        train_sources[h] = r["source_match_id"]
                    else:
                        forbidden.add(h)
    used_hashes = set()
    # Include saved human reviews from every desk, not just the training registry.
    for state_path in (ROOT / "data/annotations").glob("**/review-state.json"):
        state = json.loads(state_path.read_text())
        source = state_path.parent / "annotations.coco.json"
        if not source.is_file():
            continue
        data = json.loads(source.read_text())
        used = set(state.get("reviews", {})) | set(state.get("exclusions", {}))
        for im in data["images"]:
            if str(im["id"]) in used:
                path = state_path.parent / "images" / im["file_name"]
                if path.is_file():
                    used_hashes.add(sha256_file(path))
    frozen = json.loads(
        (
            ROOT / "data/processed/football-ball-infactory-reviewed-160-v1/dataset-manifest.json"
        ).read_text()
    )
    for split in frozen["splits"].values():
        used_hashes.update(i["sha256"] for i in split["files"])
    candidates = {}
    for group, folders in GROUPS.items():
        all_rows = []
        seen = set()
        for folder in folders:
            batch = ROOT / "data/annotations" / folder
            if not (batch / "annotations.coco.json").exists():
                continue
            data = json.loads((batch / "annotations.coco.json").read_text())
            info = data["info"]
            parent = info.get("parent_source_sha256", info["source_sha256"])
            if parent not in train_sources or parent in forbidden:
                raise ValueError("Source not assigned to training")
            for im in data["images"]:
                path = batch / "images" / im["file_name"]
                digest = sha256_file(path)
                if digest in used_hashes or digest in seen:
                    continue
                seen.add(digest)
                all_rows.append(
                    dict(
                        group=group,
                        image=im,
                        path=str(path),
                        sha256=digest,
                        parent_source_sha256=parent,
                        source_match_id=train_sources[parent],
                        source_batch=str(batch),
                    )
                )
        all_rows.sort(
            key=lambda r: r["image"].get(
                "source_timestamp_seconds", r["image"]["source_frame_index"] / 30
            )
        )
        spaced = []
        for row in all_rows:
            t = row["image"].get(
                "source_timestamp_seconds", row["image"]["source_frame_index"] / 30
            )
            if not spaced or t - spaced[-1]["time"] >= 0.4:
                row["time"] = t
                spaced.append(row)
        if len(spaced) > 100:
            spaced = [spaced[int(i)] for i in np.linspace(0, len(spaced) - 1, 100)]
        candidates[group] = spaced
        print(group, len(spaced), "unused candidates", flush=True)
    _write_json_atomic(OUT / "candidates.json", candidates)
    config = load_config(ROOT / "configs/ball-hf-full-1280-experimental.json").ball_detector
    config = replace(
        config,
        checkpoint_path=str(CHECKPOINT),
        inference_resolution=896,
        threshold=0.1,
        class_thresholds={0: 0.1},
        tiled_class_ids=[],
    )
    detector = create_detector(config)
    selected = []
    for group, rows in candidates.items():
        for idx, row in enumerate(rows):
            px = cv2.imread(row["path"])
            detections = detector.detect(px, frame_index=idx, timestamp_seconds=row["time"])
            row["predictions"] = [
                dict(score=d.confidence, bbox=[d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height])
                for d in detections
            ]
            row["predictions"].sort(key=lambda d: d["score"], reverse=True)
            top = row["predictions"][0]["score"] if row["predictions"] else 0
            second = row["predictions"][1]["score"] if len(row["predictions"]) > 1 else 0
            row["mining_priority"] = (1 - top) + (
                1 if len(row["predictions"]) > 1 and top - second < 0.25 else 0
            )
            if (idx + 1) % 25 == 0:
                print(group, idx + 1, "inferred", flush=True)
        # Include 40 difficult suggestions/abstentions and 10 stronger controls.
        ordered = sorted(rows, key=lambda r: r["mining_priority"], reverse=True)
        chosen = ordered[:40]
        chosen += sorted(
            [r for r in rows if r not in chosen],
            key=lambda r: r["predictions"][0]["score"] if r["predictions"] else 0,
            reverse=True,
        )[:10]
        chosen.sort(key=lambda r: r["time"])
        selected += chosen
    _write_json_atomic(
        OUT / "inference-audit.json",
        dict(
            checkpoint_sha256=sha256_file(CHECKPOINT),
            groups=candidates,
            selected=selected,
            training_admitted=False,
        ),
    )
    (TARGET / "images").mkdir(parents=True)
    images, annotations, mapping = [], [], []
    for i, row in enumerate(selected, 1):
        original = row["image"]
        name = f"{row['group']}-{i:03d}.jpg"
        os.link(row["path"], TARGET / "images" / name)
        images.append(
            dict(
                id=i,
                file_name=name,
                width=original["width"],
                height=original["height"],
                source_frame_index=original["source_frame_index"],
                source_timestamp_seconds=row["time"],
                source_sha256=row["parent_source_sha256"],
                parent_source_sha256=row["parent_source_sha256"],
                source_match_id=row["source_match_id"],
                ball_visibility="unreviewed",
            )
        )
        for p in row["predictions"]:
            x, y, w, h = p["bbox"]
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=i,
                    category_id=1,
                    bbox=[x, y, w, h],
                    area=w * h,
                    iscrowd=0,
                    score=p["score"],
                    proposal_status="model_suggestion_unreviewed",
                )
            )
        mapping.append(dict(image_id=i, **row))
    data = dict(
        info=dict(
            annotation_task="ball",
            annotation_status="unreviewed",
            source_match_id="mixed-training-matches",
            training_admitted=False,
            note="Three existing training sources, unused image hashes. Inspect every ball and decision; predictions are suggestions.",
        ),
        images=images,
        annotations=annotations,
        categories=[dict(id=1, name="ball")],
        licenses=[],
    )
    _write_json_atomic(TARGET / "annotations.coco.json", data)
    _write_json_atomic(
        TARGET / "selection-audit.json",
        dict(
            checkpoint_sha256=sha256_file(CHECKPOINT),
            registry_sha256=sha256_file(REGISTRY),
            images=mapping,
            training_admitted=False,
            previously_reviewed_images_excluded=True,
        ),
    )
    # Full-frame context plus top prediction crop for actual visual inspection.
    for offset in range(0, len(images), 12):
        sheet = np.full((3 * 265, 4 * 480, 3), 20, np.uint8)
        for j, im in enumerate(images[offset : offset + 12]):
            row = mapping[im["id"] - 1]
            px = cv2.imread(str(TARGET / "images" / im["file_name"]))
            panel = np.full((265, 480, 3), 20, np.uint8)
            panel[25:205, :320] = cv2.resize(px, (320, 180))
            cv2.putText(
                panel,
                f"#{im['id']} {row['group']} t{row['time']:.1f}",
                (3, 18),
                0,
                0.5,
                (255, 255, 255),
                1,
            )
            if row["predictions"]:
                x, y, w, h = row["predictions"][0]["bbox"]
                side = max(80, int(max(w, h) * 3))
                side = min(side, min(px.shape[:2]))
                x0 = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
                y0 = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
                crop = px[y0 : y0 + side, x0 : x0 + side].copy()
                cv2.rectangle(
                    crop,
                    (round(x - x0), round(y - y0)),
                    (round(x + w - x0), round(y + h - y0)),
                    (255, 0, 255),
                    1,
                )
                panel[35:195, 320:480] = cv2.resize(
                    crop, (160, 160), interpolation=cv2.INTER_NEAREST
                )
                text = f"{x:.0f},{y:.0f},{w:.0f},{h:.0f} {row['predictions'][0]['score']:.2f}"
                cv2.putText(panel, text, (3, 225), 0, 0.45, (255, 255, 255), 1)
            r, c = divmod(j, 4)
            sheet[r * 265 : (r + 1) * 265, c * 480 : (c + 1) * 480] = panel
        cv2.imwrite(str(OUT / f"selected-{offset + 1:03d}.jpg"), sheet)
    print("Review candidate batch", len(images), TARGET, flush=True)


if __name__ == "__main__":
    main()
