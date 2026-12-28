"""Broader native-crop player detector campaign; no production/default mutations."""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from football_vision.pipeline import sha256_file
from football_vision.training.expanded_players import native_crop_bounds, project_player_boxes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/expanded-player-training-v1"
EXTRA = ROOT / "data/external/player-identities/expanded-publisher-v1"
WEIGHTS = Path("data/local/models/rf-detr-small.pth")


def write(path, value, *, exclusive=True):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def prepare():
    OUT.mkdir(exist_ok=False)
    previous = json.loads(
        (
            ROOT / "outputs/player-tracking/tiny-overlap-visual-training-v1/locked-plan.json"
        ).read_text()
    )
    sources = {
        k: v
        for k, v in previous["sources"].items()
        if k in {"117092", "118576", "128058", "118575"}
    }
    for match in ["117093", "132831"]:
        receipt = json.loads((EXTRA / match / "acquisition.json").read_text())
        checksums = {v["kind"]: v["sha256"] for v in receipt["files"]}
        sources[match] = {
            "video": str(EXTRA / match / f"{match}.mp4"),
            "labels": str(EXTRA / match / f"{match}.txt"),
            "video_sha256": checksums["video"],
            "labels_sha256": checksums["labels"],
            "split": "train" if match == "117093" else "prospective_evaluation_only",
        }
    for match, spec in sources.items():
        # Explicit effective split wins over historical acquisition suggestions; nothing global is rewritten.
        spec["split"] = (
            "validation"
            if match == "118575"
            else "prospective_evaluation_only"
            if match == "132831"
            else "train"
        )
        if match == "117092":
            spec["dataset_frames"] = list(range(1000, 1500, 25)) + list(range(3500, 4000, 25))
        elif match == "118575":
            spec["dataset_frames"] = list(range(1500, 2500, 20))
        elif match == "132831":
            spec["dataset_frames"] = []
        else:
            # Inspect only admitted training-source metadata. Final and prospective sources stay closed.
            cap = cv2.VideoCapture(spec["video"])
            try:
                spec["dataset_frames"] = list(range(0, int(cap.get(7)), 25))
            finally:
                cap.release()
        for kind in ["video", "labels"]:
            if sha256_file(Path(spec[kind])) != spec[kind + "_sha256"]:
                raise ValueError("Source changed from checksum-bound acquisition")
    frozen = {}
    for path in [Path(__file__), ROOT / "src/football_vision/training/expanded_players.py"]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        frozen[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "sources": sources,
            "seed": 20261029,
            "frozen_source_sha256": frozen,
            "pretrained": str(WEIGHTS),
            "pretrained_sha256": sha256_file(WEIGHTS),
            "dataset": "Three native 1280x768 contexts per sampled source frame: tiny, overlap and uniform; occasional random context. All intersecting publisher target boxes retained at >=25% rectangle area and >=4x8px. No fabricated visibility/role labels. Original JPEG crops, no enhancement.",
            "training": {
                "epochs": 16,
                "minimum_epochs": 6,
                "batch_size": 1,
                "grad_accum_steps": 4,
                "resolution": 896,
                "lr": 5e-5,
                "lr_encoder": 5e-6,
                "early_stopping_patience": 4,
                "early_stopping_min_delta": 0.001,
                "lr_drop": 12,
                "warmup_epochs": 1.0,
            },
            "checkpoint_selection": "Best regular validation COCO AP50:95 on 118575 crop validation only. Up to 16 epochs, min6, patience4. No epoch/threshold selection on long tracking or new 132831. Runtime 896/.35, NMS .4, identical tracker. Baseline is existing COCO RF-DETR Small, same 2x3 tiles.",
            "long_evaluation": [
                {"match": "118575", "start": 0, "stop": 3000},
                {"match": "132831", "start": 0, "stop": 3000},
            ],
            "selection": "Per sequence IDF1/HOTA nondecreasing, IDSW no worse, matched observations >=99%, unmatched <=105%; target aggregate IDSW <=80% of baseline (20% reduction). Report all outcomes, not just a pass. New source is opened only after the candidate checkpoint is selected and hashed; no retuning on it. No automatic deployment.",
            "limits": "Four training clips span ~16 minutes but are not proven real-person/venue-disjoint. 118575 is heavily exposed validation, not fresh. 132831 is prospective evaluation only. 118577, old reserved time windows, existing user labels, ball models and split files stay untouched. MOT target is 22 players including keepers, not officials; no exhaustive visibility or staff classification claimed. Local GPU only.",
        },
    )
    print("PLAN LOCKED", {k: len(v["dataset_frames"]) for k, v in sources.items()}, flush=True)


def plan():
    record = json.loads((OUT / "locked-plan.json").read_text())
    for relative, checksum in record["frozen_source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Frozen campaign implementation changed")
    return record


def dataset(record):
    target = OUT / "dataset"
    target.mkdir(exist_ok=False)
    data = {
        s: {
            "info": {
                "authority": "SoccerTrack v2 publisher MOT",
                "exhaustive_visibility_review": False,
            },
            "categories": [{"id": 1, "name": "football_player", "supercategory": "football"}],
            "images": [],
            "annotations": [],
        }
        for s in ["train", "valid"]
    }
    ledger = []
    for split in data:
        (target / split).mkdir()
    for match, spec in record["sources"].items():
        if not spec["dataset_frames"]:
            continue
        split = "train" if spec["split"] == "train" else "valid"
        rows = np.loadtxt(spec["labels"], delimiter=",")
        capture = cv2.VideoCapture(spec["video"])
        width, height = int(capture.get(3)), int(capture.get(4))
        previews = []
        try:
            for index, frame in enumerate(spec["dataset_frames"]):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Missing or misaligned publisher source frame")
                truth = rows[rows[:, 0] == frame]
                if len(truth) != 22:
                    raise ValueError("Expected exactly 22 publisher player rows")
                for crop_index, bounds in enumerate(
                    native_crop_bounds(
                        truth,
                        width=width,
                        height=height,
                        frame_index=frame,
                        seed=record["seed"] + int(match),
                    )
                ):
                    boxes = project_player_boxes(truth, bounds)
                    left, top, right, bottom = bounds
                    name = f"{match}-f{frame:05d}-c{crop_index}.jpg"
                    path = target / split / name
                    pixels = image[top:bottom, left:right]
                    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError("Cannot save training pixels")
                    item = data[split]
                    image_id = len(item["images"]) + 1
                    item["images"].append(
                        {
                            "id": image_id,
                            "file_name": name,
                            "width": right - left,
                            "height": bottom - top,
                            "source_match": match,
                            "source_frame": frame,
                            "source_crop_xyxy": bounds,
                        }
                    )
                    for identity, box in boxes:
                        item["annotations"].append(
                            {
                                "id": len(item["annotations"]) + 1,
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
                            "path": str(path.relative_to(OUT)),
                            "sha256": sha256_file(path),
                            "match": match,
                            "frame": frame,
                            "bounds": bounds,
                            "boxes": boxes,
                        }
                    )
                    if (
                        index
                        in {0, len(spec["dataset_frames"]) // 2, len(spec["dataset_frames"]) - 1}
                        and crop_index == 0
                    ):
                        preview = pixels.copy()
                        for identity, (x, y, w, h) in boxes:
                            cv2.rectangle(
                                preview,
                                (round(x), round(y)),
                                (round(x + w), round(y + h)),
                                (0, 255, 255),
                                2,
                            )
                            cv2.putText(
                                preview,
                                str(identity),
                                (round(x), max(15, round(y))),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 255),
                                1,
                            )
                        previews.append(cv2.resize(preview, (640, 384)))
                if index % 40 == 0:
                    print("DATASET", match, index, "/", len(spec["dataset_frames"]), flush=True)
        finally:
            capture.release()
        if previews:
            cv2.imwrite(str(OUT / f"publisher-alignment-{match}.jpg"), np.vstack(previews))
    for split, value in data.items():
        path = target / split / "_annotations.coco.json"
        write(path, value)
        ledger.append({"path": str(path.relative_to(OUT)), "sha256": sha256_file(path)})
    write(OUT / "dataset-ledger.json", ledger)
    summary = {
        s: {
            "images": len(d["images"]),
            "boxes": len(d["annotations"]),
            "source_moments": len({(v["source_match"], v["source_frame"]) for v in d["images"]}),
        }
        for s, d in data.items()
    }
    if summary["train"]["images"] < 2000 or summary["train"]["source_moments"] < 700:
        raise ValueError("Dataset expansion unexpectedly too small")
    write(OUT / "dataset-summary.json", summary)
    print("EXPANDED DATA READY", summary, flush=True)


def train(record):
    import torch
    from pytorch_lightning import Callback, seed_everything
    from rfdetr import RFDETRSmall
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    for item in json.loads((OUT / "dataset-ledger.json").read_text()):
        if sha256_file(OUT / item["path"]) != item["sha256"]:
            raise ValueError("Dataset no longer matches frozen ledger")
    if sha256_file(WEIGHTS) != record["pretrained_sha256"] or not torch.cuda.is_available():
        raise ValueError("Original local GPU initialization unavailable")
    target = OUT / "training"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(record["seed"], workers=True)
    with torch.serialization.safe_globals([argparse.Namespace]):
        original = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    mapped = {k: v.clone() for k, v in original["model"].items()}
    changed = []
    for name, value in list(mapped.items()):
        if "class_embed" in name and name.endswith(("weight", "bias")):
            mapped[name] = value[[1, value.shape[0] - 1]].clone()
            changed.append(name)
    if len(changed) != 28:
        raise ValueError("Unexpected COCO person-head initialization")
    initial = OUT / "player-initialization.pth"
    torch.save({"model": mapped}, initial)
    settings = record["training"]
    wrapper = RFDETRSmall(
        device="cuda",
        resolution=settings["resolution"],
        num_classes=1,
        pretrain_weights=str(initial),
        gradient_checkpointing=True,
    )
    config = TrainConfig(
        dataset_dir=str(OUT / "dataset"),
        output_dir=str(target),
        class_names=["football_player"],
        epochs=settings["epochs"],
        batch_size=1,
        grad_accum_steps=4,
        lr=settings["lr"],
        lr_encoder=settings["lr_encoder"],
        lr_drop=settings["lr_drop"],
        warmup_epochs=settings["warmup_epochs"],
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
        checkpoint_interval=4,
        early_stopping=True,
        early_stopping_patience=settings["early_stopping_patience"],
        early_stopping_min_delta=settings["early_stopping_min_delta"],
        early_stopping_use_ema=False,
        progress_bar=None,
        seed=record["seed"],
    )
    module = RFDETRModelModule(wrapper.model_config, config)
    loaded = module.model.state_dict()
    if any(not torch.equal(loaded[k].cpu(), mapped[k]) for k in changed):
        raise ValueError("Trainer rebuilt different classification initialization")
    write(
        OUT / "initialization.json",
        {
            "mapped_tensors": changed,
            "initialization_sha256": sha256_file(initial),
            "actual_training_module_heads_verified": True,
            "limits": "Mapping is on disk before RFDETRModelModule reconstruction, not only in the throwaway wrapper.",
        },
    )
    del original, mapped, wrapper, loaded
    started = time.perf_counter()
    history = []

    class Progress(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 100 == 0:
                current = {
                    "status": "training",
                    "epoch": trainer.current_epoch + 1,
                    "maximum_epochs": settings["epochs"],
                    "batch": batch_idx,
                    "batches": trainer.num_training_batches,
                    "elapsed_seconds": time.perf_counter() - started,
                    "default_changed": False,
                }
                write(OUT / "status.json", current, exclusive=False)
                print("EXPANDED DETECTOR", json.dumps(current), flush=True)

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            metrics = {
                str(k): float(v.detach().cpu()) if hasattr(v, "detach") else float(v)
                for k, v in trainer.callback_metrics.items()
                if np.size(v.detach().cpu().numpy() if hasattr(v, "detach") else v) == 1
            }
            history.append(
                {
                    "epoch": trainer.current_epoch + 1,
                    "metrics": metrics,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            write(OUT / "learning-curves.json", history, exclusive=False)
            print("VALIDATION CURVE", trainer.current_epoch + 1, metrics, flush=True)

    trainer = build_trainer(
        config,
        module.model_config,
        accelerator="gpu",
        devices=1,
        min_epochs=settings["minimum_epochs"],
        num_sanity_val_steps=0,
    )
    trainer.callbacks.append(Progress())
    try:
        trainer.fit(module, RFDETRDataModule(module.model_config, config))
        best = target / "checkpoint_best_regular.pth"
        if not best.is_file() or not history:
            raise ValueError("No validation-selected detector checkpoint")
        write(
            OUT / "candidate.json",
            {
                "checkpoint": str(best),
                "sha256": sha256_file(best),
                "selection": record["checkpoint_selection"],
                "epochs_completed": trainer.current_epoch,
                "elapsed_seconds": time.perf_counter() - started,
                "fresh_match_opened": False,
                "initialization_receipt_sha256": sha256_file(OUT / "initialization.json"),
            },
        )
        write(
            OUT / "status.json",
            {
                "status": "detector_training_completed",
                "epochs_completed": trainer.current_epoch,
                "default_changed": False,
            },
            exclusive=False,
        )
    except BaseException as exc:
        write(
            OUT / "status.json",
            {
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "error": repr(exc),
                "default_changed": False,
            },
            exclusive=False,
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "dataset", "train"])
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else {"dataset": dataset, "train": train}[stage](plan())
