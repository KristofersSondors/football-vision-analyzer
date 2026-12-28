"""Build camera-sized player crops from admitted training and validation moments."""

import argparse
import importlib.metadata
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from expanded_player_detector import OUT as BASE
from expanded_player_detector import ROOT, write
from fit_hard_player_detector import checked

from football_vision.common.config import load_config
from football_vision.detection.rfdetr import _tile_bounds
from football_vision.pipeline import sha256_file
from football_vision.training.camera_scale_players import select_camera_training_views
from football_vision.training.expanded_players import project_player_boxes

OUT = BASE.parent / "camera-scale-player-training-20261113-v1"


def prepare():
    previous = checked()
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json").detector
    OUT.mkdir(exist_ok=False)
    sources = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/training/camera_scale_players.py",
        ROOT / "src/football_vision/training/expanded_players.py",
        ROOT / "src/football_vision/detection/rfdetr.py",
    ]:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "initial": previous["initial"],
            "sources": previous["sources"],
            "source_sha256": sources,
            "parent_annotations_sha256": {
                split: sha256_file(BASE / "dataset" / split / "_annotations.coco.json")
                for split in ["train", "valid"]
            },
            "packages": {
                name: importlib.metadata.version(name)
                for name in ["rfdetr", "torch", "torchvision", "opencv-python", "numpy"]
            },
            "seed": 20261113,
            "tile_grid": {
                "rows": config.tile_rows,
                "columns": config.tile_columns,
                "overlap_ratio": config.tile_overlap_ratio,
            },
            "training_views": "Per admitted training moment, rotate through two nonempty native 2x3 camera tiles; add a full frame every fifth admitted moment. Do not center or zoom on a target box. Retain all publisher targets using the existing 4x8 native-pixel /25pct rectangle-intersection policy. No mined unmatched pool. Include every one of the 2277 previous replay crops. Every image exactly once each epoch.",
            "validation_views": "Keep the original150 validation crops/2313 boxes exactly. A separate aligned_valid set contains all six camera tiles and a full frame from only the same50 already admitted118575 validation moments. These are correlated extra views, not new independent footage. No validation views enter training.",
            "training": {
                "epochs": 2,
                "resolution": 896,
                "batch_size": 1,
                "grad_accum_steps": 4,
                "lr": 5e-6,
                "lr_encoder": 5e-7,
                "lr_drop": 1,
                "warmup_epochs": 0.25,
            },
            "selection": "At original confidence.35/NMS.4 with legacy adapter semantics, measure initial and both epoch exports on BOTH validation sets. Require original crop TP>=99pct initial, precision>=initial minus.005 on both sets, aligned FN<=90pct initial, and aligned tiny/overlap matches>=initial. Choose max aligned TP, original TP, summed precision, earlier epoch. If neither epoch passes, stop without full-video testing; do not evaluate a failed fallback. No lowering of tracker birth/high thresholds or score changes. The opt-in threshold guard is not used for this training comparison, keeping its controls consistent.",
            "evaluation": "Only a validation-passing new export may be evaluated on the same two3000-frame development clips, using the unchanged previous confirmed-birth offline pipeline and camera filters. Preserve the initial model and370/240-switch control results. No retuning on video results; no automatic defaults. The20pct fewer misses,10pct fewer switches,0.5pp precision tolerance and nondecreasing IDF1/HOTA gates still apply on each video, in addition to older release requirements.",
            "limits": "Training-only4 sources117092/117093/118576/128058. 117092 only previously admitted1000:1500/3500:4000 sampled frames. No132831/118575 training images. Final118577/new-time and older reserves remain sealed. Publisher boxes are not manually exhaustive visibility/staff labels. Local GPU only; no library updates, ball training or old artifact/default modifications. New recipe is a controlled trial, not proof of causation or generalization.",
        },
    )


def plan():
    checked()
    p = json.loads((OUT / "locked-plan.json").read_text())
    for name, expected in p["source_sha256"].items():
        if sha256_file(ROOT / name) != expected:
            raise ValueError("Camera-scale dataset source changed after lock")
    for split, expected in p["parent_annotations_sha256"].items():
        if sha256_file(BASE / "dataset" / split / "_annotations.coco.json") != expected:
            raise ValueError("Original replay/validation annotations changed")
    if p["packages"] != {name: importlib.metadata.version(name) for name in p["packages"]}:
        raise ValueError("Training libraries changed after declaration")
    return p


def admitted_rows(path, frames):
    wanted, result = set(frames), defaultdict(list)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            values = line.strip().split(",")
            if not values or int(values[0]) not in wanted:
                continue
            result[int(values[0])].append([float(v) for v in values])
    return {frame: np.asarray(result[frame], float).reshape(-1, 10) for frame in frames}


def dataset():
    p = plan()
    target = OUT / "dataset"
    target.mkdir(exist_ok=False)
    data, ledger = {}, []
    previous_ledger = {
        r["path"]: r["sha256"] for r in json.loads((BASE / "dataset-ledger.json").read_text())
    }
    for split in ["train", "valid"]:
        (target / split).mkdir()
        data[split] = json.loads((BASE / "dataset" / split / "_annotations.coco.json").read_text())
        for image in data[split]["images"]:
            source = BASE / "dataset" / split / image["file_name"]
            destination = target / split / image["file_name"]
            shutil.copy2(source, destination)
            if sha256_file(destination) != previous_ledger[str(source.relative_to(BASE))]:
                raise ValueError("Replay or validation pixel mismatch")
            if split == "train":
                image["sampling_cohort"] = "replay"
            ledger.append(
                {
                    "path": str(destination.relative_to(OUT)),
                    "sha256": sha256_file(destination),
                    "split": split,
                    "match": image["source_match"],
                    "frame": image["source_frame"],
                }
            )
    (target / "aligned_valid").mkdir()
    data["aligned_valid"] = {
        "info": {
            "authority": "Publisher boxes; camera-aligned views of existing validation moments",
            "independent_new_moments": 0,
        },
        "categories": data["valid"]["categories"],
        "images": [],
        "annotations": [],
    }
    original_valid_frames = sorted({r["source_frame"] for r in data["valid"]["images"]})
    if len(original_valid_frames) != 50:
        raise ValueError("Original validation membership changed")
    jobs = [
        (match, "train", source["dataset_frames"])
        for match, source in p["sources"].items()
        if source["split"] == "train"
    ]
    jobs.append(("118575", "aligned_valid", original_valid_frames))
    created = 0
    for match, split, frames in jobs:
        spec = p["sources"][match]
        if split == "train" and (
            match in {"118575", "132831", "118577"} or spec["split"] != "train"
        ):
            raise ValueError("Forbidden training source")
        if any(frame not in spec["dataset_frames"] for frame in frames):
            raise ValueError("Unadmitted source moment")
        if match == "117092" and any(
            not (1000 <= frame < 1500 or 3500 <= frame < 4000) for frame in frames
        ):
            raise ValueError("Reserved117092 moment")
        for kind in ["video", "labels"]:
            if sha256_file(Path(spec[kind])) != spec[kind + "_sha256"]:
                raise ValueError("Publisher source changed")
        labels = admitted_rows(spec["labels"], frames)
        capture = cv2.VideoCapture(spec["video"])
        try:
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 25:
                raise ValueError("Missing video or changed source timing")
            for position, frame in enumerate(frames):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, pixels = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Misaligned camera-scale source frame")
                height, width = pixels.shape[:2]
                bounds = _tile_bounds(frame_width=width, frame_height=height, **p["tile_grid"])
                selected = (
                    select_camera_training_views(labels[frame], bounds, position=position)
                    if split == "train"
                    else list(range(len(bounds)))
                )
                views = [(f"tile{index}", bounds[index], "camera_tiles") for index in selected]
                if split == "aligned_valid" or position % 5 == 0:
                    views.append(("full", (0, 0, width, height), "full_frame"))
                for view, rectangle, cohort in views:
                    left, top, right, bottom = rectangle
                    filename = f"aligned-{match}-f{frame:05d}-{view}.jpg"
                    destination = target / split / filename
                    if not cv2.imwrite(
                        str(destination),
                        pixels[top:bottom, left:right],
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    ):
                        raise ValueError("Camera-scale crop not saved")
                    image_id = len(data[split]["images"]) + 1
                    data[split]["images"].append(
                        {
                            "id": image_id,
                            "file_name": filename,
                            "width": right - left,
                            "height": bottom - top,
                            "source_match": match,
                            "source_frame": frame,
                            "source_crop_xyxy": list(rectangle),
                            "sampling_cohort": cohort,
                        }
                    )
                    for identity, box in project_player_boxes(labels[frame], rectangle):
                        data[split]["annotations"].append(
                            {
                                "id": len(data[split]["annotations"]) + 1,
                                "image_id": image_id,
                                "category_id": 1,
                                "bbox": box,
                                "area": box[2] * box[3],
                                "iscrowd": 0,
                                "source_track_id": identity,
                            }
                        )
                    ledger.append(
                        {
                            "path": str(destination.relative_to(OUT)),
                            "sha256": sha256_file(destination),
                            "split": split,
                            "match": match,
                            "frame": frame,
                            "bounds": list(rectangle),
                            "cohort": cohort,
                        }
                    )
                    created += 1
                if position % 50 == 0:
                    write(
                        OUT / "status.json",
                        {
                            "status": "building_camera_scale_data",
                            "source": match,
                            "source_moments": position + 1,
                            "total_source_moments": len(frames),
                            "new_views_created": created,
                            "default_changed": False,
                        },
                        exclusive=False,
                    )
                    print(
                        "CAMERA DATA",
                        split,
                        match,
                        position + 1,
                        "/",
                        len(frames),
                        "views",
                        created,
                        flush=True,
                    )
        finally:
            capture.release()
    summary = {}
    for split, value in data.items():
        path = target / split / "_annotations.coco.json"
        write(path, value)
        ledger.append({"path": str(path.relative_to(OUT)), "sha256": sha256_file(path)})
        by_id = {r["id"]: r for r in value["images"]}
        heights = defaultdict(list)
        for row in value["annotations"]:
            image = by_id[row["image_id"]]
            heights[image.get("sampling_cohort", "original_validation")].append(
                row["bbox"][3] * 896 / image["height"]
            )
        summary[split] = {
            "images": len(value["images"]),
            "boxes": len(value["annotations"]),
            "cohorts": dict(
                Counter(r.get("sampling_cohort", "original_validation") for r in value["images"])
            ),
            "input_heights": {
                name: {
                    "median": float(np.median(values)),
                    "fraction_below_32": float(np.mean(np.asarray(values) < 32)),
                }
                for name, values in heights.items()
            },
        }
    if data["valid"] != json.loads((BASE / "dataset/valid/_annotations.coco.json").read_text()):
        raise ValueError("Original validation was changed")
    if summary["train"]["cohorts"]["replay"] != 2277:
        raise ValueError("Ordinary replay images were lost")
    write(OUT / "dataset-ledger.json", ledger)
    write(OUT / "dataset-summary.json", summary)
    write(
        OUT / "status.json",
        {"status": "camera_scale_dataset_ready", "default_changed": False},
        exclusive=False,
    )
    print("CAMERA SCALE DATA READY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "dataset"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "dataset": dataset}[args.stage]()
    except Exception as error:
        if OUT.exists():
            write(
                OUT / "status.json",
                {"status": "failed", "error": repr(error), "default_changed": False},
                exclusive=False,
            )
        raise
