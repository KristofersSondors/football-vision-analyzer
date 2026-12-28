"""Reuse existing human labels for targeted, multi-match native crop training."""

import copy
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/annotations/multimatch-hard-crops-v2"
REG = ROOT / "data/annotations/soccertrack-human-ball-crops-v1/training-splits.json"
# Conservative visual selection from v1 contact sheets. Original human labels
# remain unchanged; ambiguous older labels are not amplified with more crops.
VISUALLY_SELECTED = {
    "ball-v1-train-amateur": {108, 1452, 1488, 1764, 1896, 2532, 2640, 3324},
    "ball-v3-train-france-usa": {54516, 54600, 234084, 234264, 360660, 360732},
}
RECHECK = {
    "soccertrack-ball-boot-assisted-v1": {142, 224},
    "ball-v1-train-amateur": {444, 672, 984, 2004, 2160, 3228, 3444, 3540},
    "ball-v3-train-france-usa": {
        54000,
        54744,
        54792,
        90768,
        90852,
        90924,
        159624,
        234732,
        360840,
        360948,
    },
}


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    registry = json.loads(REG.read_text())
    diagnosis = json.loads(
        (ROOT / "outputs/reports/human-crops-miss-diagnosis-v1.json").read_text()
    )
    misses = {
        r["frame"]
        for r in diagnosis["frames"]
        if r["category"] == "no_nearby_candidate_at_saved_detector_floor"
    }
    parents = [
        "soccertrack-ball-boot-assisted-v1",
        "ball-v1-train-amateur",
        "ball-v3-train-france-usa",
    ]
    summaries = []
    for name in parents:
        parent = ROOT / "data/annotations" / name
        labels = parent / "annotations.reviewed.coco.json"
        _verify_review_export(labels)
        digest = sha256_file(labels)
        data = json.loads(labels.read_text())
        boxes = {a["image_id"]: a for a in data["annotations"]}
        candidates = [i for i in data["images"] if i["id"] in boxes]
        if name.startswith("soccertrack"):
            if digest != diagnosis["labels_sha256"]:
                raise ValueError("Diagnosis is stale")
            chosen = [i for i in candidates if i["source_frame_index"] in misses - RECHECK[name]]
            record = next(
                b
                for b in registry["splits"]["train"]["batches"]
                if b["batch_dir"].endswith("soccertrack-human-ball-crops-v1")
            )
        else:
            chosen = [i for i in candidates if i["source_frame_index"] in VISUALLY_SELECTED[name]]
            if len(chosen) != len(VISUALLY_SELECTED[name]):
                raise ValueError("Visual selection is incomplete")
            record = next(
                b for b in registry["splits"]["train"]["batches"] if b["batch_dir"].endswith(name)
            )
        target = OUT / name
        (target / "images").mkdir(parents=True)
        audit_path = target / "selection.json"
        write(
            audit_path,
            {
                "identity_recheck_frames": sorted(RECHECK[name]),
                "tightness_recheck_frames": [],
                "parent_labels_sha256": digest,
                "purpose": "Existing reviewed positive boxes, not new pseudo-labels",
                "review_note": "Assistant visually inspected v1 contact sheets; conservative subset only. Excluded frames need human recheck, not automatically incorrect.",
                "selected_frames": [i["source_frame_index"] for i in chosen],
            },
        )
        images, annotations, tiles = [], [], []
        for item in chosen:
            pixels = cv2.imread(str(parent / "images" / item["file_name"]))
            if pixels is None:
                raise ValueError("Missing source image")
            x, y, w, h = boxes[item["id"]]["bbox"]
            for size in (320, 640):
                if min(item["width"], item["height"]) < size or max(w, h) >= size:
                    raise ValueError("Crop does not fit")
                # Off-centre crop policy; no rescaling and no new annotation guesses.
                dx = size * (0.3 + (item["id"] % 5) * 0.1)
                dy = size * (0.3 + (item["id"] % 3) * 0.15)
                left = max(0, min(item["width"] - size, int(x + w / 2 - dx)))
                top = max(0, min(item["height"] - size, int(y + h / 2 - dy)))
                if not (left <= x and top <= y and x + w <= left + size and y + h <= top + size):
                    raise ValueError("Truncated box")
                filename = f"{item['source_frame_index']:08d}-{size}.png"
                if not cv2.imwrite(
                    str(target / "images" / filename), pixels[top : top + size, left : left + size]
                ):
                    raise ValueError("Image write failed")
                image = copy.deepcopy(item)
                image.update(
                    id=len(images) + 1,
                    file_name=filename,
                    width=size,
                    height=size,
                    parent_image_id=item["id"],
                    source_crop_xywh=[left, top, size, size],
                )
                images.append(image)
                ann = copy.deepcopy(boxes[item["id"]])
                ann.update(
                    id=len(annotations) + 1,
                    image_id=image["id"],
                    bbox=[x - left, y - top, w, h],
                    area=w * h,
                )
                annotations.append(ann)
            cx = max(0, min(item["width"] - 64, round(x + w / 2) - 32))
            cy = max(0, min(item["height"] - 64, round(y + h / 2) - 32))
            tile = cv2.resize(pixels[cy : cy + 64, cx : cx + 64], (192, 192))
            cv2.rectangle(
                tile,
                (round((x - cx) * 3), round((y - cy) * 3)),
                (round((x + w - cx) * 3), round((y + h - cy) * 3)),
                (255, 0, 255),
                1,
            )
            tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, str(item["source_frame_index"]), (5, 18), 0, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
        info = {
            "annotation_task": "ball",
            "annotation_status": "reviewed",
            "source_sha256": record["source_sha256"],
            "parent_source_sha256": record["parent_source_sha256"],
            "source_match_id": record["source_match_id"],
            "derived_human_review": {
                "labels_path": str(labels),
                "labels_sha256": digest,
                "state_sha256": sha256_file(parent / "review-state.json"),
                "audit_path": str(audit_path),
                "audit_sha256": sha256_file(audit_path),
            },
        }
        write(
            target / "annotations.reviewed.coco.json",
            {
                "info": info,
                "images": images,
                "annotations": annotations,
                "categories": data["categories"],
            },
        )
        _verify_review_export(target / "annotations.reviewed.coco.json")
        validate_coco_file(
            target / "annotations.reviewed.coco.json", require_reviewed=True, task="ball"
        )
        registry["splits"]["train"]["batches"].append(
            {k: info[k] for k in ("source_sha256", "parent_source_sha256", "source_match_id")}
            | {
                "batch_dir": target.relative_to(ROOT).as_posix(),
                "images": len(images),
                "review_status": "reviewed",
                "reviewed_annotations": len(annotations),
                "reviewed_negatives": 0,
            }
        )
        for start in range(0, len(tiles), 16):
            page = tiles[start : start + 16] + [np.zeros_like(tiles[0])] * (
                16 - len(tiles[start : start + 16])
            )
            cv2.imwrite(
                str(target / f"inspection-{start // 16 + 1}.jpg"),
                np.vstack([np.hstack(page[i : i + 4]) for i in range(0, 16, 4)]),
            )
        summaries.append({"batch": name, "source_frames": len(chosen), "crops": len(images)})
    write(OUT / "training-splits.json", registry)
    write(
        OUT / "summary.json",
        {
            "batches": summaries,
            "new_human_labels": 0,
            "test_read": False,
            "note": "Two crop scales per existing reviewed frame; correlated, training-only. Conservative selection after visual inspection of all v1 contact sheets. Exclusions do not remove older copies already present in the parent training dataset.",
        },
    )
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
