"""Two-epoch full-detector trial with full replay coverage and two-set validation."""

import argparse
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from expanded_player_detector import ROOT, write
from prepare_camera_scale_players import OUT, plan
from prepare_hard_player_detector import detector_config

from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.camera_scale_validation import (
    camera_scale_counts,
    camera_validation_guards,
)
from football_vision.evaluation.player_detection_diagnostics import complete_detection_counts
from football_vision.pipeline import sha256_file
from football_vision.training.camera_scale_players import covering_epoch_indices


def prepare():
    plan()
    sources = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/evaluation/camera_scale_validation.py",
    ]:
        relative = path.relative_to(ROOT)
        target = OUT / "fit-source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "fit-plan.json",
        {
            "source_sha256": sources,
            "parent_plan_sha256": sha256_file(OUT / "locked-plan.json"),
            "dataset_ledger_sha256": sha256_file(OUT / "dataset-ledger.json"),
        },
    )


def checked():
    p = plan()
    lock = json.loads((OUT / "fit-plan.json").read_text())
    if (
        sha256_file(OUT / "locked-plan.json") != lock["parent_plan_sha256"]
        or sha256_file(OUT / "dataset-ledger.json") != lock["dataset_ledger_sha256"]
    ):
        raise ValueError("Frozen camera trial recipe/data changed")
    for relative, expected in lock["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Camera trainer changed after lock")
    return p


def fit():
    from pytorch_lightning import Callback, seed_everything
    from rfdetr import RFDETRSmall
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from torch.utils.data import DataLoader, Sampler

    p = checked()
    if (sys.stdout.encoding or "").lower().replace("-", "") != "utf8":
        raise ValueError("Set PYTHONIOENCODING=utf-8 before training to avoid losing epoch exports")
    if (
        not torch.cuda.is_available()
        or sha256_file(Path(p["initial"]["checkpoint"])) != p["initial"]["sha256"]
    ):
        raise ValueError("Local GPU or frozen starting model unavailable")
    for row in json.loads((OUT / "dataset-ledger.json").read_text()):
        if sha256_file(OUT / row["path"]) != row["sha256"]:
            raise ValueError("Camera trial pixels or labels changed")
        if row.get("split") == "train" and (
            p["sources"][row["match"]]["split"] != "train"
            or row["frame"] not in p["sources"][row["match"]]["dataset_frames"]
        ):
            raise ValueError("Non-training or unadmitted image in fit")
    torch.set_num_threads(4)
    seed_everything(p["seed"], workers=True)
    folder = OUT / "training"
    folder.mkdir(exist_ok=False)
    (folder / "epochs").mkdir()
    with torch.serialization.safe_globals([argparse.Namespace]):
        template = torch.load(p["initial"]["checkpoint"], map_location="cpu", weights_only=True)
    initial = template.pop("model")
    settings = p["training"]
    wrapper = RFDETRSmall(
        device="cpu",
        resolution=896,
        num_classes=1,
        pretrain_weights=p["initial"]["checkpoint"],
        gradient_checkpointing=True,
    )
    config = TrainConfig(
        dataset_dir=str(OUT / "dataset"),
        output_dir=str(folder),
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
        checkpoint_interval=1,
        early_stopping=False,
        progress_bar=None,
        seed=p["seed"],
    )
    module = RFDETRModelModule(wrapper.model_config, config)
    state = module.model.state_dict()
    if set(state) != set(initial) or any(
        not torch.equal(state[key].cpu(), value) for key, value in initial.items()
    ):
        raise ValueError("Actual training module failed exact starting-tensor verification")
    trainable = sum(v.numel() for v in module.model.parameters() if v.requires_grad)
    if trainable < 30_000_000:
        raise ValueError("Expected actual full-detector fine-tuning")
    write(
        OUT / "initialization.json",
        {
            "actual_training_tensors_verified": len(state),
            "head_tensors_verified": sum("class_embed" in key for key in state),
            "trainable_parameters": trainable,
            "checkpoint_sha256": p["initial"]["sha256"],
        },
    )
    del wrapper, state
    data = json.loads((OUT / "dataset/train/_annotations.coco.json").read_text())
    cohorts = {r["id"]: r["sampling_cohort"] for r in data["images"]}

    class CoverageModule(RFDETRDataModule):
        def train_dataloader(self):
            dataset = self._require_dataset(self._dataset_train, "fit")
            if set(dataset.ids) != set(cohorts) or len(dataset) != len(cohorts):
                raise ValueError("COCO dataset indices changed")
            owner = self

            class Draws(Sampler):
                def __len__(self):
                    return len(dataset)

                def __iter__(self):
                    epoch = owner.trainer.current_epoch
                    indices = covering_epoch_indices(len(dataset), seed=p["seed"], epoch=epoch)
                    receipt = {
                        "epoch": epoch + 1,
                        "source_positions": indices,
                        "source_image_ids": [dataset.ids[i] for i in indices],
                        "every_image_once": True,
                    }
                    path = OUT / f"draws-epoch-{epoch + 1:02d}.json"
                    if path.exists():
                        if json.loads(path.read_text()) != receipt:
                            raise ValueError("Source draw order changed within epoch")
                    else:
                        write(path, receipt)
                    return iter(indices)

            return DataLoader(
                dataset,
                batch_size=1,
                sampler=Draws(),
                collate_fn=self._collate_fn,
                num_workers=0,
                pin_memory=True,
            )

    started, history = time.perf_counter(), []

    class Proof(Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            self.actual = Counter()

        def on_after_backward(self, trainer, pl_module):
            path = OUT / "gradient-proof.json"
            if trainer.global_step == 0 and not path.exists():
                values = {
                    name: float(v.grad.detach().float().norm().cpu())
                    for name, v in pl_module.model.named_parameters()
                    if v.grad is not None
                }
                backbone = sum(v > 0 for name, v in values.items() if "backbone" in name)
                heads = sum(v > 0 for name, v in values.items() if "class_embed" in name)
                if not backbone or not heads:
                    raise ValueError("Backbone/head gradients absent")
                write(
                    path,
                    {
                        "nonzero_backbone_tensors": backbone,
                        "nonzero_head_tensors": heads,
                        "gradient_norms": values,
                    },
                )

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            for target in batch[1]:
                identity = int(target["image_id"].item())
                self.actual[identity] += 1
                if self.actual[identity] != 1:
                    raise ValueError("An image repeated before the complete replay epoch ended")
            if batch_idx % 100 == 0:
                progress = {
                    "status": "training",
                    "epoch": trainer.current_epoch + 1,
                    "epochs": settings["epochs"],
                    "batch": batch_idx + 1,
                    "batches": trainer.num_training_batches,
                    "elapsed_seconds": time.perf_counter() - started,
                    "default_changed": False,
                }
                write(OUT / "status.json", progress, exclusive=False)
                print("CAMERA SCALE TRAINING", json.dumps(progress), flush=True)

        def on_train_epoch_end(self, trainer, pl_module):
            if set(self.actual) != set(cohorts) or any(v != 1 for v in self.actual.values()):
                raise ValueError("Some training/replay images were not seen exactly once")
            totals = Counter(cohorts[key] for key in self.actual)
            write(
                OUT / f"actual-draws-epoch-{trainer.current_epoch + 1:02d}.json",
                {
                    "images": len(self.actual),
                    "cohorts": dict(totals),
                    "every_image_once": True,
                    "source_image_counts": dict(self.actual),
                },
            )

        def on_validation_start(self, trainer, pl_module):
            if not trainer.sanity_checking:
                trainer.save_checkpoint(
                    folder / f"epoch-{trainer.current_epoch + 1:02d}-before-validation.ckpt"
                )

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            state = {
                key: value.detach().cpu().clone()
                for key, value in pl_module.model.state_dict().items()
            }
            changed = [key for key in state if not torch.equal(state[key], initial[key])]
            backbone, heads = (
                sum("backbone" in key for key in changed),
                sum("class_embed" in key for key in changed),
            )
            if (
                not backbone
                or not heads
                or any(not torch.isfinite(value).all() for value in state.values())
            ):
                raise ValueError("Invalid learned detector export")
            epoch = trainer.current_epoch + 1
            path = folder / "epochs" / f"epoch-{epoch:02d}.pth"
            partial = path.with_suffix(".pth.part")
            torch.save(
                {**template, "model": state, "epoch": epoch - 1, "args": config.model_dump()},
                partial,
            )
            partial.replace(path)
            history.append(
                {
                    "epoch": epoch,
                    "checkpoint": str(path),
                    "sha256": sha256_file(path),
                    "changed_tensors": len(changed),
                    "changed_backbone_tensors": backbone,
                    "changed_head_tensors": heads,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            write(OUT / "learning-curves.json", history, exclusive=False)
            print("CAMERA EPOCH EXPORTED", json.dumps(history[-1]), flush=True)

    trainer = build_trainer(
        config, module.model_config, accelerator="gpu", devices=1, num_sanity_val_steps=0
    )
    trainer.callbacks.append(Proof())
    trainer.fit(module, CoverageModule(module.model_config, config))
    if len(history) != settings["epochs"]:
        raise ValueError("Incomplete camera-scale fit")
    write(
        OUT / "fit-completed.json",
        {
            "epochs": history,
            "elapsed_seconds": time.perf_counter() - started,
            "default_changed": False,
        },
    )


def select():
    p = checked()
    fitted = json.loads((OUT / "fit-completed.json").read_text())
    models = [{"epoch": 0, **p["initial"]}, *fitted["epochs"]]
    results = {}
    torch.set_num_threads(4)
    for model in models:
        if sha256_file(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError("Validation model changed")
        detector = RFDETRDetector(
            replace(
                detector_config(p),
                checkpoint_path=model["checkpoint"],
                threshold=0.35,
                class_thresholds={0: 0.35},
                inference_resolution=896,
            )
        )
        by_split, prediction_files = {}, {}
        prediction_folder = OUT / "validation" / str(model["epoch"])
        prediction_folder.mkdir(parents=True, exist_ok=False)
        for split in ["valid", "aligned_valid"]:
            data = json.loads((OUT / "dataset" / split / "_annotations.coco.json").read_text())
            annotations = defaultdict(list)
            for row in data["annotations"]:
                x, y, w, h = row["bbox"]
                annotations[row["image_id"]].append([x, y, x + w, y + h])
            counts = Counter()
            prediction_path = prediction_folder / f"{split}.jsonl"
            with prediction_path.open("x", encoding="utf-8") as prediction_stream:
                for image in data["images"]:
                    pixels = cv2.imread(str(OUT / "dataset" / split / image["file_name"]))
                    rows = class_aware_nms(
                        detector.detect(
                            pixels,
                            frame_index=image["source_frame"],
                            timestamp_seconds=image["source_frame"] / 25,
                        ),
                        iou_threshold=0.4,
                    )
                    prediction_stream.write(
                        json.dumps(
                            {"image_id": image["id"], "detections": [row.to_dict() for row in rows]}
                        )
                        + "\n"
                    )
                    counts.update(
                        camera_scale_counts(
                            annotations[image["id"]],
                            [
                                [r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence]
                                for r in rows
                            ],
                            threshold=0.35,
                            width=image["width"],
                            height=image["height"],
                        )
                    )
            by_split[split] = complete_detection_counts(counts)
            prediction_files[split] = {
                "path": str(prediction_path.relative_to(OUT)),
                "sha256": sha256_file(prediction_path),
            }
        results[str(model["epoch"])] = {
            "model": model,
            "counts": by_split,
            "prediction_files": prediction_files,
        }
        print("CAMERA VALIDATION", model["epoch"], json.dumps(by_split), flush=True)
        del detector
        torch.cuda.empty_cache()
    baseline = results["0"]["counts"]
    eligible = []
    for epoch, result in results.items():
        if epoch == "0":
            continue
        result["guards"] = camera_validation_guards(result["counts"], baseline)
        if all(result["guards"].values()):
            eligible.append(result)
    chosen = (
        max(
            eligible,
            key=lambda r: (
                r["counts"]["aligned_valid"]["TP"],
                r["counts"]["valid"]["TP"],
                sum(v["precision"] for v in r["counts"].values()),
                -r["model"]["epoch"],
            ),
        )
        if eligible
        else None
    )
    write(
        OUT / "validation-selection.json",
        {
            "results": results,
            "candidate": chosen,
            "full_videos_used_for_selection": False,
            "default_changed": False,
        },
    )
    if chosen is not None:
        write(
            OUT / "candidate.json",
            {**chosen["model"], "threshold": 0.35, "nms_iou": 0.4, "crop_guards_passed": True},
        )
    write(
        OUT / "status.json",
        {
            "status": "validation_passed_awaiting_fixed_video_tests"
            if chosen
            else "completed_without_validation_passing_candidate",
            "default_changed": False,
        },
        exclusive=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit", "select"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "fit": fit, "select": select}[args.stage]()
    except Exception as error:
        if OUT.exists():
            write(
                OUT / "status.json",
                {"status": "failed", "error": repr(error), "default_changed": False},
                exclusive=False,
            )
        raise
