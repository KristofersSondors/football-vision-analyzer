"""Independent source/box/hash verification before the expanded detector fit."""

import json
from pathlib import Path

import cv2
import numpy as np
from expanded_player_detector import OUT, plan, write

from football_vision.pipeline import sha256_file


def main():
    record = plan()
    entries = json.loads((OUT / "dataset-ledger.json").read_text())
    for item in entries:
        if sha256_file(OUT / item["path"]) != item["sha256"]:
            raise ValueError("Image or annotation checksum mismatch")
    counts, source_checks = {}, []
    for split in ["train", "valid"]:
        data = json.loads((OUT / "dataset" / split / "_annotations.coco.json").read_text())
        image_lookup = {v["id"]: v for v in data["images"]}
        target_lookup = {}
        for row in data["annotations"]:
            target_lookup.setdefault(row["image_id"], []).append(row)
        independent_targets = 0
        for match, spec in record["sources"].items():
            images = [v for v in image_lookup.values() if v["source_match"] == match]
            if not images:
                continue
            if spec["split"] != ("train" if split == "train" else "validation"):
                raise ValueError("Split contamination")
            if match == "117092" and any(
                not (1000 <= v["source_frame"] < 1500 or 3500 <= v["source_frame"] < 4000)
                for v in images
            ):
                raise ValueError("Old reserved/tracking time entered training")
            labels = np.loadtxt(spec["labels"], delimiter=",")
            capture = cv2.VideoCapture(spec["video"])
            try:
                for image in images:
                    left, top, right, bottom = image["source_crop_xyxy"]
                    source = labels[labels[:, 0] == image["source_frame"]]
                    expected = []
                    for _, identity, x, y, w, h, *_ in source:
                        x1, y1 = max(left, x), max(top, y)
                        x2, y2 = min(right, x + w), min(bottom, y + h)
                        if x2 - x1 >= 4 and y2 - y1 >= 8 and (x2 - x1) * (y2 - y1) >= 0.25 * w * h:
                            expected.append(
                                (int(identity), [x1 - left, y1 - top, x2 - x1, y2 - y1])
                            )
                    actual = [
                        (v["source_track_id"], v["bbox"])
                        for v in target_lookup.get(image["id"], [])
                    ]
                    if actual != expected:
                        raise ValueError(
                            "Not every intersecting publisher target was exported correctly"
                        )
                    independent_targets += len(actual)
                for image in [images[i] for i in np.linspace(0, len(images) - 1, 5, dtype=int)]:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, image["source_frame"])
                    ok, pixels = capture.read()
                    if not ok:
                        raise ValueError("Cannot reconstruct sampled source pixels")
                    left, top, right, bottom = image["source_crop_xyxy"]
                    ok, encoded = cv2.imencode(
                        ".jpg", pixels[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )
                    original = (OUT / "dataset" / split / image["file_name"]).read_bytes()
                    if not ok or encoded.tobytes() != original:
                        raise ValueError("Source image does not reproduce exported crop bytes")
                    source_checks.append(
                        {"match": match, "frame": image["source_frame"], "exact_jpeg": True}
                    )
            finally:
                capture.release()
        counts[split] = {
            "images": len(image_lookup),
            "boxes_independently_reconstructed": independent_targets,
        }
    write(
        OUT / "dataset-verification.json",
        {
            "all_file_hashes_verified": len(entries),
            "counts": counts,
            "native_source_checks": source_checks,
            "final_reserve_opened": False,
            "prospective_132831_pixels_or_labels_parsed": False,
            "script_sha256": sha256_file(Path(__file__)),
            "limits": "Computational provenance and 25 native-pixel samples, not exhaustive human visibility or role review.",
        },
    )
    print("DATASET VERIFIED", counts, len(source_checks), flush=True)


if __name__ == "__main__":
    main()
