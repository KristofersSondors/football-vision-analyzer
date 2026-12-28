"""Measure actual replay/hard-case exposure and inspect mined training targets."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from diagnose_focused_player_regression import OUT, plan
from expanded_player_detector import write
from prepare_hard_player_detector import OUT as PRIOR

from football_vision.pipeline import sha256_file


def distribution(values):
    values = np.asarray(values, float)
    return (
        {
            "n": len(values),
            "p10": float(np.quantile(values, 0.1)),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
            "fraction_below_32_input_pixels": float(np.mean(values < 32)),
        }
        if len(values)
        else {"n": 0}
    )


def main():
    plan()
    data = json.loads((PRIOR / "dataset/train/_annotations.coco.json").read_text())
    valid = json.loads((PRIOR / "dataset/valid/_annotations.coco.json").read_text())
    images = {r["id"]: r for r in data["images"]}
    ids = sorted(images)
    exposure = Counter()
    for epoch in range(1, 7):
        draws = json.loads((PRIOR / f"draws-epoch-{epoch:02d}.json").read_text())
        actual = json.loads((PRIOR / f"actual-draws-epoch-{epoch:02d}.json").read_text())
        reconstructed = Counter()
        for position in draws["source_positions"]:
            image = images[ids[position]]
            exposure[image["id"]] += 1
            reconstructed[image["sampling_cohort"]] += 1
        if dict(reconstructed) != actual:
            raise ValueError("Actual sampled dataset exposure differs from receipts")
    annotations = defaultdict(list)
    native_heights, effective_heights = defaultdict(list), defaultdict(list)
    repeated_heights = defaultdict(list)
    for row in data["annotations"]:
        image = images[row["image_id"]]
        annotations[image["id"]].append(row)
        cohort = image["sampling_cohort"]
        native = row["bbox"][3]
        effective = native * 896 / image["height"]
        native_heights[cohort].append(native)
        effective_heights[cohort].append(effective)
        repeated_heights[cohort].extend([effective] * exposure[image["id"]])
    valid_images = {r["id"]: r for r in valid["images"]}
    valid_heights = [
        r["bbox"][3] * 896 / valid_images[r["image_id"]]["height"] for r in valid["annotations"]
    ]
    selected = json.loads((PRIOR / "mining/selected.json").read_text())
    grouped = defaultdict(list)
    for item in selected:
        grouped[item["match"], item["frame"]].append(item)
    serials = {}
    for key in sorted(grouped):
        for item in grouped[key]:
            serials[len(serials) + 1] = item
    missing_focal, focal_heights, focal_available = [], defaultdict(list), defaultdict(list)
    for image in images.values():
        if image["sampling_cohort"] not in {"tiny", "overlap"}:
            continue
        serial = int(Path(image["file_name"]).stem.rsplit("-", 1)[1])
        target = serials[serial]
        if (target["match"], target["frame"], target["cohort"]) != (
            image["source_match"],
            image["source_frame"],
            image["sampling_cohort"],
        ):
            raise ValueError("Mined target and emitted filename no longer align")
        focal = [r for r in annotations[image["id"]] if r["source_track_id"] == target["identity"]]
        if len(focal) != 1:
            missing_focal.append(image["file_name"])
            continue
        focal_heights[target["cohort"]].append(focal[0]["bbox"][3] * 896 / image["height"])
        focal_available[target["cohort"]].append((image, focal[0]))
    cohorts = {}
    for name in ["replay", "tiny", "overlap", "negative"]:
        members = [r for r in images.values() if r["sampling_cohort"] == name]
        counts = [exposure[r["id"]] for r in members]
        cohorts[name] = {
            "unique_images": len(members),
            "actual_image_draws": sum(counts),
            "never_drawn_images": counts.count(0),
            "mean_repetitions": float(np.mean(counts)),
            "min_repetitions": min(counts),
            "max_repetitions": max(counts),
            "all_target_native_heights": distribution(native_heights[name]),
            "all_target_input_heights": distribution(effective_heights[name]),
            "actual_sampled_target_input_heights": distribution(repeated_heights[name]),
            "mined_focal_target_input_heights": distribution(focal_heights[name]),
        }
    result = {
        "cohorts": cohorts,
        "validation_target_input_heights": distribution(valid_heights),
        "mined_positive_target_missing_from_annotations": missing_focal,
        "dataset_ledger_sha256": sha256_file(PRIOR / "dataset-ledger.json"),
        "auditor_sha256": sha256_file(Path(__file__)),
        "limits": "Input box heights assume the actual square 896 resize. Exposure counts are image draws, not independent moments or players. Geometry audit is not exhaustive visual verification or evidence of causation. No annotations or training images modified.",
    }
    write(OUT / "training-exposure-audit.json", result)
    previews = OUT / "training-target-inspection"
    previews.mkdir(exist_ok=False)
    preview_receipts = []
    for cohort, items in focal_available.items():
        seen = set()
        for image, annotation in items:
            if image["source_match"] in seen:
                continue
            seen.add(image["source_match"])
            pixels = cv2.imread(str(PRIOR / "dataset/train" / image["file_name"]))
            x, y, w, h = annotation["bbox"]
            crop_width, crop_height = min(240, image["width"]), min(160, image["height"])
            left = round(np.clip(x + w / 2 - crop_width / 2, 0, image["width"] - crop_width))
            top = round(np.clip(y + h / 2 - crop_height / 2, 0, image["height"] - crop_height))
            crop = pixels[top : top + crop_height, left : left + crop_width].copy()
            for row in annotations[image["id"]]:
                bx, by, bw, bh = row["bbox"]
                colour = (0, 210, 255) if row == annotation else (70, 170, 70)
                cv2.rectangle(
                    crop,
                    (round(bx - left), round(by - top)),
                    (round(bx + bw - left), round(by + bh - top)),
                    colour,
                    1,
                )
            crop = cv2.resize(crop, (960, 640), interpolation=cv2.INTER_NEAREST)
            canvas = np.full((700, 960, 3), 24, np.uint8)
            canvas[60:] = crop
            cv2.putText(
                canvas,
                f"TRAIN {cohort} / {image['source_match']} frame {image['source_frame']} / ID {annotation['source_track_id']}",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Yellow: mined publisher target / native height {h:.1f}px / 4x nearest-neighbour inspection",
                (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            target_path = previews / f"{cohort}-{image['source_match']}.png"
            if not cv2.imwrite(str(target_path), canvas):
                raise ValueError("Training-target inspection image not saved")
            preview_receipts.append(
                {
                    "path": str(target_path.relative_to(OUT)),
                    "image": image["file_name"],
                    "crop_xywh": [left, top, crop_width, crop_height],
                    "target_id": annotation["source_track_id"],
                    "source_image_sha256": sha256_file(
                        PRIOR / "dataset/train" / image["file_name"]
                    ),
                    "preview_sha256": sha256_file(target_path),
                }
            )
    write(previews / "receipt.json", preview_receipts)
    print(
        json.dumps(
            {
                "cohort_exposure": {
                    k: {
                        q: v[q]
                        for q in [
                            "unique_images",
                            "actual_image_draws",
                            "never_drawn_images",
                            "mean_repetitions",
                        ]
                    }
                    for k, v in cohorts.items()
                },
                "missing_mined_positive_labels": len(missing_focal),
                "preview_images": len(preview_receipts),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
