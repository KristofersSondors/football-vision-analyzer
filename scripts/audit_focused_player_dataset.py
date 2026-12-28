"""Independently verify focused crop labels, split admission and immutable replay."""

import json
from collections import Counter, defaultdict

import cv2
import numpy as np
from expanded_player_detector import OUT as BASE
from expanded_player_detector import write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT

from football_vision.pipeline import sha256_file


def main():
    p = checked()
    ledger = json.loads((OUT / "dataset-ledger.json").read_text())
    for entry in ledger:
        if sha256_file(OUT / entry["path"]) != entry["sha256"]:
            raise ValueError("Dataset ledger hash mismatch")
    data = {
        split: json.loads((OUT / "dataset" / split / "_annotations.coco.json").read_text())
        for split in ["train", "valid"]
    }
    parent = {
        split: json.loads((BASE / "dataset" / split / "_annotations.coco.json").read_text())
        for split in ["train", "valid"]
    }
    if data["valid"] != parent["valid"]:
        raise ValueError("Validation annotation or metadata changed")
    labels = {
        match: np.loadtxt(spec["labels"], delimiter=",").reshape(-1, 10)
        for match, spec in p["sources"].items()
        if spec["split"] == "train"
    }
    parent_images = {r["id"]: r for r in parent["train"]["images"]}
    parent_annotations = defaultdict(list)
    for row in parent["train"]["annotations"]:
        parent_annotations[row["image_id"]].append(row)
    annotations = defaultdict(list)
    for row in data["train"]["annotations"]:
        annotations[row["image_id"]].append(row)
    counts, boxes, match_counts = Counter(), Counter(), Counter()
    for image in data["valid"]["images"]:
        name = image["file_name"]
        if sha256_file(OUT / "dataset/valid" / name) != sha256_file(BASE / "dataset/valid" / name):
            raise ValueError("Validation pixels changed")
    for image in data["train"]["images"]:
        match, frame = image["source_match"], image["source_frame"]
        cohort = image["sampling_cohort"]
        if (
            p["sources"][match]["split"] != "train"
            or frame not in p["sources"][match]["dataset_frames"]
        ):
            raise ValueError("Non-training or unapproved frame found")
        if match in {"118575", "132831", "118577"}:
            raise ValueError("Evaluation/final source entered training")
        if match == "117092" and not (1000 <= frame < 1500 or 3500 <= frame < 4000):
            raise ValueError("Reserved 117092 time entered training")
        path = OUT / "dataset/train" / image["file_name"]
        pixels = cv2.imread(str(path))
        if pixels is None or list(pixels.shape[:2]) != [image["height"], image["width"]]:
            raise ValueError("Image dimensions differ from label metadata")
        if cohort == "replay":
            original = {k: v for k, v in image.items() if k != "sampling_cohort"}
            if original != parent_images[image["id"]]:
                raise ValueError("Replay metadata changed")
            if sha256_file(path) != sha256_file(BASE / "dataset/train" / image["file_name"]):
                raise ValueError("Replay pixels changed")
            if annotations[image["id"]] != parent_annotations[image["id"]]:
                raise ValueError("Replay annotations changed")
        else:
            # Independent rectangle arithmetic, not the production projection helper.
            source = labels[match][labels[match][:, 0] == frame]
            left, top, right, bottom = image["source_crop_xyxy"]
            expected = {}
            for row in source:
                identity = int(row[1])
                x, y, w, h = row[2:6]
                x1, y1 = max(left, x), max(top, y)
                x2, y2 = min(right, x + w), min(bottom, y + h)
                cw, ch = max(0, x2 - x1), max(0, y2 - y1)
                if cw >= 4 and ch >= 8 and cw * ch >= 0.25 * w * h:
                    expected[identity] = [x1 - left, y1 - top, cw, ch]
            actual = {r["source_track_id"]: r["bbox"] for r in annotations[image["id"]]}
            if len(actual) != len(annotations[image["id"]]) or set(actual) != set(expected):
                raise ValueError("Missing, duplicate or extra publisher target in focused crop")
            if any(not np.allclose(actual[k], expected[k], rtol=0, atol=1e-8) for k in actual):
                raise ValueError("Focused box geometry differs from publisher source")
        for row in annotations[image["id"]]:
            x, y, w, h = row["bbox"]
            if not (0 <= x < x + w <= image["width"] and 0 <= y < y + h <= image["height"]):
                raise ValueError("Training box outside its actual crop")
        counts[cohort] += 1
        boxes[cohort] += len(annotations[image["id"]])
        match_counts[match] += 1
    result = {
        "all_dataset_hashes_verified": len(ledger),
        "training_images": sum(counts.values()),
        "training_boxes": sum(boxes.values()),
        "cohort_images": dict(counts),
        "cohort_boxes": dict(boxes),
        "training_sources": dict(match_counts),
        "independent_focused_crop_geometry_verified": sum(
            v for k, v in counts.items() if k != "replay"
        ),
        "validation_pixels_and_annotations_unchanged": True,
        "replay_pixels_annotations_metadata_unchanged": True,
        "evaluation_and_reserved_frames_in_training": 0,
        "limits": "Publisher identities/boxes retained, not manually reannotated. Overlap means rectangle geometry, not measured occlusion. Unmatched contexts are not exhaustively verified background. Clip separation is not proof of person or full-match separation.",
        "fit_plan_sha256": sha256_file(OUT / "fit-plan.json"),
        "dataset_ledger_sha256": sha256_file(OUT / "dataset-ledger.json"),
    }
    write(OUT / "dataset-independent-audit.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
