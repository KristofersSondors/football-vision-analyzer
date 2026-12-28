"""Isolated publisher-supervised player detector pilot; does not bypass ball review."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/player-detector-pilot-v1"
WEIGHTS = Path("data/local/models/rf-detr-small.pth")
CORPUS = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
NIGHT = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def crop_boxes(truth, bounds):
    left, top, right, bottom = bounds
    boxes = []
    for _, identity, x, y, width, height, *_ in truth:
        x1, y1 = max(x, left), max(y, top)
        x2, y2 = min(x + width, right), min(y + height, bottom)
        if x2 - x1 >= 4 and y2 - y1 >= 8:
            boxes.append(
                (int(identity), [float(x1 - left), float(y1 - top), float(x2 - x1), float(y2 - y1)])
            )
    return boxes


def prepare():
    OUT.mkdir(exist_ok=False)
    sources = {
        "117092": {
            "video": "data/local/117092.mp4",
            "labels": str(NIGHT),
            "split": "train",
        },
        "118576": {
            "video": str(CORPUS / "118576/118576.mp4"),
            "labels": str(CORPUS / "118576/118576.txt"),
            "split": "train",
        },
        "118575": {
            "video": str(CORPUS / "118575/118575.mp4"),
            "labels": str(CORPUS / "118575/118575.txt"),
            "split": "valid",
        },
    }
    for spec in sources.values():
        spec.update({k + "_sha256": sha256_file(Path(spec[k])) for k in ["video", "labels"]})
    plan = {
        "sources": sources,
        "train_frames": list(range(1000, 1500, 50)) + list(range(3500, 4000, 50)),
        "valid_frames": list(range(1500, 1750, 25)),
        "native_crops": [768, 512],
        "maximum_images_per_training_match": 128,
        "maximum_validation_images": 64,
        "sampling": "Fixed native grid. Deterministic SHA-ranked 3:1 positive/empty crops per match. "
        "All intersecting publisher player boxes included if at least 4x8px after clipping. "
        "No separate keeper/referee class inferred from MOT identities.",
        "class_names": ["football_player"],
        "initialization": "Existing COCO RF-DETR Small; copy class 1 person and last background "
        "classification rows into binary head for decoder and every encoder group; other tensors unchanged.",
        "training": {
            "epochs": 2,
            "batch_size": 1,
            "grad_accum_steps": 4,
            "resolution": 640,
            "lr": 5e-5,
            "lr_encoder": 5e-6,
            "seed": 42,
        },
        "selection": "Evaluate fixed final epoch 2, not best exposed-validation epoch. "
        "Require per-clip IDF1/HOTA nondecreasing, IDSW no increase, matched coverage >=99%, "
        "unmatched <=105% and combined matched gain >=1% on first/5750/day1500, then day4250 "
        "new-time confirmation only if screening passes. Compare identical pipeline at .35 confidence.",
        "source_weights_sha256": sha256_file(WEIGHTS),
        "scope": "One-class football players including keepers, not a fully trained role classifier. "
        "Publisher annotations, not assistant-drafted or user-reviewed new boxes. Officials/staff "
        "are not target players. Existing labels, ball datasets and global split registry unmodified. "
        "No final 118577 data, cloud charges, downloads or automatic deployment.",
        "script_sha256": sha256_file(Path(__file__)),
    }
    write_json(OUT / "locked-plan.json", plan)
    datasets = {
        s: {
            "info": {
                "annotation_task": "publisher_football_players",
                "annotation_authority": "SoccerTrack publisher MOT labels; source alignment spot-checked",
                "human_reviewed_by_project_user": False,
            },
            "categories": [{"id": 1, "name": "football_player", "supercategory": "football"}],
            "images": [],
            "annotations": [],
        }
        for s in ["train", "valid"]
    }
    manifest = []
    for match, spec in sources.items():
        split = spec["split"]
        source = cv2.VideoCapture(spec["video"])
        truth = np.loadtxt(spec["labels"], delimiter=",")
        frames = plan["train_frames" if split == "train" else "valid_frames"]
        width, height = int(source.get(3)), int(source.get(4))
        locations = [
            (int(x), int(y), int(x) + 768, int(y) + 512)
            for y in np.linspace(0, height - 512, int(np.ceil(height / 400)))
            for x in np.linspace(0, width - 768, int(np.ceil(width / 640)))
        ]
        candidates = []
        for frame in frames:
            rows = truth[truth[:, 0] == frame]
            for bounds in locations:
                boxes = crop_boxes(rows, bounds)
                name = f"{match}-{frame:05d}-{bounds[0]:04d}-{bounds[1]:04d}.jpg"
                candidates.append(
                    (hashlib.sha256(name.encode()).hexdigest(), name, frame, bounds, boxes)
                )
        limit = 128 if split == "train" else 64
        positives = sorted(c for c in candidates if c[-1])[: 3 * limit // 4]
        negatives = sorted(c for c in candidates if not c[-1])[: limit - len(positives)]
        selected = sorted(positives + negatives, key=lambda c: (c[2], c[1]))
        folder = OUT / "dataset" / split
        folder.mkdir(parents=True, exist_ok=True)
        current, image = None, None
        try:
            for _, name, frame, bounds, boxes in selected:
                if frame != current:
                    source.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = source.read()
                    if not ok or round(source.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Training source frame missing/misaligned")
                    current = frame
                left, top, right, bottom = bounds
                target = folder / name
                if not cv2.imwrite(
                    str(target), image[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 95]
                ):
                    raise ValueError("Cannot export native training crop")
                data = datasets[split]
                image_id = len(data["images"]) + 1
                data["images"].append(
                    {
                        "id": image_id,
                        "file_name": name,
                        "width": 768,
                        "height": 512,
                        "source_match_id": match,
                        "source_frame_index": frame,
                        "source_crop_xyxy": list(bounds),
                    }
                )
                for identity, box in boxes:
                    data["annotations"].append(
                        {
                            "id": len(data["annotations"]) + 1,
                            "image_id": image_id,
                            "category_id": 1,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                            "source_track_id": identity,
                        }
                    )
                manifest.append(
                    {
                        "path": str(target.relative_to(OUT)),
                        "sha256": sha256_file(target),
                        "source_match": match,
                        "frame": frame,
                        "bounds": list(bounds),
                        "boxes": boxes,
                    }
                )
        finally:
            source.release()
        print("Prepared publisher-labelled match", match, len(selected), flush=True)
    for split, data in datasets.items():
        path = OUT / "dataset" / split / "_annotations.coco.json"
        write_json(path, data)
        manifest.append({"path": str(path.relative_to(OUT)), "sha256": sha256_file(path)})
    write_json(OUT / "dataset-ledger.json", manifest)
    write_json(
        OUT / "dataset-summary.json",
        {
            s: {"images": len(d["images"]), "boxes": len(d["annotations"])}
            for s, d in datasets.items()
        },
    )
    print("DATA READY", flush=True)


def train():
    from pytorch_lightning import seed_everything
    from rfdetr import RFDETRSmall

    plan = json.loads((OUT / "locked-plan.json").read_text())
    if (
        plan["script_sha256"] != sha256_file(Path(__file__))
        or sha256_file(WEIGHTS) != plan["source_weights_sha256"]
    ):
        raise ValueError("Locked code or pretrained weights changed")
    for item in json.loads((OUT / "dataset-ledger.json").read_text()):
        if sha256_file(OUT / item["path"]) != item["sha256"]:
            raise ValueError("Frozen training image/annotation changed")
    target = OUT / "training"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(42, workers=True)
    status = {"status": "training", "default_changed": False, "epochs": 2}
    write_json(OUT / "status.json", status)
    try:
        model = RFDETRSmall(
            device="cuda",
            resolution=640,
            num_classes=1,
            pretrain_weights=str(WEIGHTS),
            gradient_checkpointing=True,
        )
        # Allow only the known standard-library metadata type in the local official checkpoint.
        with torch.serialization.safe_globals([argparse.Namespace]):
            original = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"]
        state = model.model.model.state_dict()
        changed = []
        for name, value in state.items():
            if "class_embed" in name and name.endswith(("weight", "bias")):
                if name not in original or value.shape[0] != 2 or original[name].shape[0] < 3:
                    raise ValueError("Unexpected classification-head architecture")
                value.copy_(original[name][[1, original[name].shape[0] - 1]])
                changed.append(name)
        if not changed:
            raise ValueError("Person-class initialization was not exercised")
        write_json(
            OUT / "initialization.json",
            {
                "mapped_head_tensors": changed,
                "classes": ["football_player"],
                "rfdetr": importlib.metadata.version("rfdetr"),
            },
        )
        settings = plan["training"]
        model.train(
            dataset_dir=str(OUT / "dataset"),
            output_dir=str(target),
            class_names=["football_player"],
            epochs=settings["epochs"],
            batch_size=1,
            grad_accum_steps=4,
            lr=settings["lr"],
            lr_encoder=settings["lr_encoder"],
            num_workers=0,
            multi_scale=False,
            expanded_scales=False,
            scale_jitter=False,
            use_ema=False,
            tensorboard=False,
            wandb=False,
            mlflow=False,
            clearml=False,
            run_test=False,
            checkpoint_interval=1,
            early_stopping=False,
            seed=42,
        )
        status["status"] = "completed"
        status["fixed_epoch_checkpoint"] = str(target / "checkpoint_1.ckpt")
    except BaseException as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(OUT / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train"])
    args = parser.parse_args()
    prepare() if args.stage == "prepare" else train()
