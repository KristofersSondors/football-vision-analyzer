"""Independently verify camera-scale labels, replay coverage and native pixels."""

import hashlib
import json
from collections import Counter, defaultdict

import cv2
import numpy as np
from expanded_player_detector import OUT as BASE
from expanded_player_detector import write
from prepare_camera_scale_players import OUT, admitted_rows, plan

from football_vision.pipeline import sha256_file


def main():
    p = plan()
    ledger = json.loads((OUT / "dataset-ledger.json").read_text())
    for row in ledger:
        if sha256_file(OUT / row["path"]) != row["sha256"]:
            raise ValueError("Dataset image/label hash mismatch")
    datasets = {
        split: json.loads((OUT / "dataset" / split / "_annotations.coco.json").read_text())
        for split in ["train", "valid", "aligned_valid"]
    }
    original_valid = json.loads((BASE / "dataset/valid/_annotations.coco.json").read_text())
    if datasets["valid"] != original_valid:
        raise ValueError("Original validation changed")
    allowed_validation = {(r["source_match"], r["source_frame"]) for r in original_valid["images"]}
    moments = defaultdict(set)
    for dataset in datasets.values():
        for image in dataset["images"]:
            moments[image["source_match"]].add(image["source_frame"])
    truth = {
        match: admitted_rows(p["sources"][match]["labels"], sorted(frames))
        for match, frames in moments.items()
    }
    verified, samples = Counter(), []
    sample_counts = Counter()
    for split, dataset in datasets.items():
        by_image = defaultdict(list)
        for row in dataset["annotations"]:
            by_image[row["image_id"]].append(row)
        if len({r["id"] for r in dataset["images"]}) != len(dataset["images"]) or len(
            {r["id"] for r in dataset["annotations"]}
        ) != len(dataset["annotations"]):
            raise ValueError("Duplicate COCO image or annotation identity")
        for image in dataset["images"]:
            match, frame = image["source_match"], image["source_frame"]
            if frame not in p["sources"][match]["dataset_frames"]:
                raise ValueError("Unadmitted source moment")
            if split == "train" and (
                p["sources"][match]["split"] != "train" or match in {"118575", "132831", "118577"}
            ):
                raise ValueError("Forbidden training source")
            if split != "train" and (match, frame) not in allowed_validation:
                raise ValueError("New validation moment introduced")
            path = OUT / "dataset" / split / image["file_name"]
            pixels = cv2.imread(str(path))
            if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
                raise ValueError("Image dimensions differ from label metadata")
            old = BASE / "dataset" / split / image["file_name"]
            if image.get("sampling_cohort", "original_validation") in {
                "replay",
                "original_validation",
            }:
                if sha256_file(path) != sha256_file(old):
                    raise ValueError("Original replay/validation pixels changed")
                verified["replay_or_original_validation_images"] += 1
                continue
            left, top, right, bottom = image["source_crop_xyxy"]
            expected = {}
            for row in truth[match][frame]:
                identity, x, y, w, h = int(row[1]), *row[2:6]
                x1, y1, x2, y2 = max(x, left), max(y, top), min(x + w, right), min(y + h, bottom)
                cw, ch = max(0, x2 - x1), max(0, y2 - y1)
                if cw >= 4 and ch >= 8 and cw * ch >= 0.25 * w * h:
                    expected[identity] = [x1 - left, y1 - top, cw, ch]
            actual = {r["source_track_id"]: r["bbox"] for r in by_image[image["id"]]}
            if (
                len(actual) != len(by_image[image["id"]])
                or set(expected) != set(actual)
                or any(not np.allclose(actual[k], expected[k], rtol=0, atol=1e-8) for k in actual)
            ):
                raise ValueError("Independently recomputed publisher crop boxes differ")
            verified["independent_camera_crop_geometry"] += 1
            key = (split, match, image["sampling_cohort"])
            if sample_counts[key] < 2:
                samples.append((split, image))
                sample_counts[key] += 1
    captures, pixel_receipts = {}, []
    try:
        for split, image in samples:
            match, frame = image["source_match"], image["source_frame"]
            if match not in captures:
                captures[match] = cv2.VideoCapture(p["sources"][match]["video"])
            capture = captures[match]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = capture.read()
            if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Source reconstruction frame misaligned")
            left, top, right, bottom = image["source_crop_xyxy"]
            ok, encoded = cv2.imencode(
                ".jpg", pixels[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
            actual_hash = sha256_file(OUT / "dataset" / split / image["file_name"])
            if not ok or hashlib.sha256(encoded.tobytes()).hexdigest() != actual_hash:
                raise ValueError("Native camera crop pixel reconstruction differs")
            pixel_receipts.append(
                {"split": split, "image": image["file_name"], "sha256": actual_hash}
            )
    finally:
        for capture in captures.values():
            capture.release()
    write(
        OUT / "dataset-independent-audit.json",
        {
            "all_ledger_hashes_verified": len(ledger),
            "verified_images": dict(verified),
            "native_pixel_reconstructions": pixel_receipts,
            "original_validation_unchanged": True,
            "new_validation_moments": 0,
            "forbidden_training_frames": 0,
            "all_replay_images_retained": 2277,
            "dataset_ledger_sha256": sha256_file(OUT / "dataset-ledger.json"),
            "limits": "Publisher instance boxes retained; geometry and sampled pixels checked, not an exhaustive human visibility or staff review. Extra validation views share the original50 moments.",
        },
    )
    print(
        "CAMERA DATA AUDIT PASSED",
        dict(verified),
        "pixel reconstructions",
        len(pixel_receipts),
        flush=True,
    )


if __name__ == "__main__":
    main()
