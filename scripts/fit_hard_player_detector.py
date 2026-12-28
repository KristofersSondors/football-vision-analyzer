"""Real full-detector fine-tuning with exact hard-case/replay epoch quotas."""

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from expanded_player_detector import ROOT, write
from prepare_hard_player_detector import OUT, detector_config, plan
from scipy.optimize import linear_sum_assignment

from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file
from football_vision.training.expanded_players import bbox_iou_matrix
from football_vision.training.hard_player_sampling import balanced_epoch_indices


def prepare():
    p = plan()
    hashes = {}
    for path in [Path(__file__), ROOT / "src/football_vision/training/hard_player_sampling.py"]:
        relative = path.relative_to(ROOT)
        destination = OUT / "fit-source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "fit-plan.json",
        {
            "source_sha256": hashes,
            "parent_sha256": sha256_file(OUT / "locked-plan.json"),
            "dataset_ledger_sha256": sha256_file(OUT / "dataset-ledger.json"),
            "training": p["training"],
            "quota": p["quota"],
            "validation_selection": p["validation_selection"],
        },
    )


def checked():
    p = plan()
    lock = json.loads((OUT / "fit-plan.json").read_text())
    if (
        sha256_file(OUT / "locked-plan.json") != lock["parent_sha256"]
        or sha256_file(OUT / "dataset-ledger.json") != lock["dataset_ledger_sha256"]
    ):
        raise ValueError("Focused training data protocol changed")
    for relative, checksum in lock["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Focused trainer changed after lock")
    return p


def fit():
    from pytorch_lightning import Callback, seed_everything
    from rfdetr import RFDETRSmall
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from torch.utils.data import DataLoader, Sampler

    p = checked()
    for entry in json.loads((OUT / "dataset-ledger.json").read_text()):
        if sha256_file(OUT / entry["path"]) != entry["sha256"]:
            raise ValueError("Frozen focused image or label changed")
        if entry.get("split") == "train" and p["sources"][entry["match"]]["split"] != "train":
            raise ValueError("Evaluation frame entered training ledger")
    if (
        sha256_file(Path(p["initial"]["checkpoint"])) != p["initial"]["sha256"]
        or not torch.cuda.is_available()
    ):
        raise ValueError("Starting model or local CUDA unavailable")
    folder = OUT / "training"
    folder.mkdir(exist_ok=False)
    epochs_folder = folder / "epochs"
    epochs_folder.mkdir()
    torch.set_num_threads(4)
    seed_everything(p["seed"], workers=True)
    with torch.serialization.safe_globals([argparse.Namespace]):
        template = torch.load(p["initial"]["checkpoint"], map_location="cpu", weights_only=True)
    initial = template.pop("model")
    settings = p["training"]
    wrapper = RFDETRSmall(
        device="cpu",
        resolution=settings["resolution"],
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
        grad_accum_steps=settings["grad_accum_steps"],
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
        checkpoint_interval=2,
        early_stopping=False,
        progress_bar=None,
        seed=p["seed"],
    )
    module = RFDETRModelModule(wrapper.model_config, config)
    loaded = module.model.state_dict()
    if set(loaded) != set(initial) or any(
        not torch.equal(loaded[k].cpu(), v) for k, v in initial.items()
    ):
        raise ValueError("Actual trainer did not retain every starting model tensor")
    trainable = sum(v.numel() for v in module.model.parameters() if v.requires_grad)
    if trainable < 30_000_000:
        raise ValueError("Expected full detector fine-tuning, not a frozen/cached head")
    write(
        OUT / "initialization.json",
        {
            "checkpoint_sha256": p["initial"]["sha256"],
            "actual_training_tensors_verified": len(initial),
            "trainable_parameters": trainable,
            "head_tensors_verified": sum("class_embed" in k for k in initial),
        },
    )
    del wrapper, loaded
    train_data = json.loads((OUT / "dataset/train/_annotations.coco.json").read_text())
    image_cohort = {r["id"]: r["sampling_cohort"] for r in train_data["images"]}

    class BalancedModule(RFDETRDataModule):
        def train_dataloader(self):
            dataset = self._require_dataset(self._dataset_train, "fit")
            pools = defaultdict(list)
            for position, identity in enumerate(dataset.ids):
                pools[image_cohort[identity]].append(position)
            if len(image_cohort) != len(dataset):
                raise ValueError("Sampler dataset positions do not match the frozen COCO IDs")
            owner = self

            class Draws(Sampler):
                def __len__(self):
                    return sum(p["quota"].values())

                def __iter__(self):
                    epoch = owner.trainer.current_epoch
                    indices, counts = balanced_epoch_indices(
                        dict(pools), seed=p["seed"], epoch=epoch, quota=p["quota"]
                    )
                    receipt = {
                        "epoch": epoch + 1,
                        "cohorts": counts,
                        "draws_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
                        "source_positions": indices,
                    }
                    target = OUT / f"draws-epoch-{epoch + 1:02d}.json"
                    if target.exists():
                        if json.loads(target.read_text()) != receipt:
                            raise ValueError("Actual sampler draws changed within an epoch")
                    else:
                        write(target, receipt)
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

    class Progress(Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            self.actual = Counter()

        def on_after_backward(self, trainer, pl_module):
            if trainer.current_epoch == 0 and trainer.global_step == 0:
                values = {
                    name: float(v.grad.detach().float().norm().cpu())
                    for name, v in pl_module.model.named_parameters()
                    if v.grad is not None
                }
                backbone = sum(value > 0 for name, value in values.items() if "backbone" in name)
                heads = sum(value > 0 for name, value in values.items() if "class_embed" in name)
                if not backbone or not heads:
                    raise ValueError("Backbone/classifier gradients absent")
                target = OUT / "gradient-proof.json"
                if not target.exists():
                    write(
                        target,
                        {
                            "nonzero_backbone_tensors": backbone,
                            "nonzero_classifier_tensors": heads,
                            "gradient_norms": values,
                        },
                    )

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            for item in batch[1]:
                self.actual[image_cohort[int(item["image_id"].item())]] += 1
            if batch_idx % 50 == 0:
                progress = {
                    "status": "training",
                    "epoch": trainer.current_epoch + 1,
                    "epochs": settings["epochs"],
                    "batch": batch_idx + 1,
                    "batches": trainer.num_training_batches,
                    "elapsed_seconds": time.perf_counter() - started,
                    "actual_draws": dict(self.actual),
                    "default_changed": False,
                }
                write(OUT / "status.json", progress, exclusive=False)
                print("FOCUSED TRAINING", json.dumps(progress), flush=True)

        def on_train_epoch_end(self, trainer, pl_module):
            if dict(self.actual) != p["quota"]:
                raise ValueError("Actual trained batch mixture differs from declared quotas")
            write(
                OUT / f"actual-draws-epoch-{trainer.current_epoch + 1:02d}.json", dict(self.actual)
            )

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            state = {k: v.detach().cpu().clone() for k, v in pl_module.model.state_dict().items()}
            changed = [k for k in state if not torch.equal(state[k], initial[k])]
            if not any("backbone" in k for k in changed) or not any(
                "class_embed" in k for k in changed
            ):
                raise ValueError("Saved detector has no verified backbone/head update")
            epoch = trainer.current_epoch + 1
            target = epochs_folder / f"epoch-{epoch:02d}.pth"
            payload = {
                **template,
                "model": state,
                "epoch": trainer.current_epoch,
                "args": config.model_dump(),
            }
            partial = target.with_suffix(".pth.part")
            torch.save(payload, partial)
            partial.replace(target)
            metrics = {
                str(k): float(v.detach().cpu())
                for k, v in trainer.callback_metrics.items()
                if hasattr(v, "numel") and v.numel() == 1
            }
            history.append(
                {
                    "epoch": epoch,
                    "checkpoint": str(target),
                    "sha256": sha256_file(target),
                    "changed_tensors": len(changed),
                    "changed_backbone_tensors": sum("backbone" in k for k in changed),
                    "changed_head_tensors": sum("class_embed" in k for k in changed),
                    "metrics": metrics,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            write(OUT / "learning-curves.json", history, exclusive=False)
            print("FOCUSED EPOCH SAVED", json.dumps(history[-1]), flush=True)

    trainer = build_trainer(
        config, module.model_config, accelerator="gpu", devices=1, num_sanity_val_steps=0
    )
    trainer.callbacks.append(Progress())
    trainer.fit(module, BalancedModule(module.model_config, config))
    if len(history) != settings["epochs"]:
        raise ValueError("Focused training did not complete every planned epoch")
    write(
        OUT / "fit-completed.json",
        {
            "epochs": history,
            "elapsed_seconds": time.perf_counter() - started,
            "default_changed": False,
        },
    )
    write(
        OUT / "status.json",
        {
            "status": "training_completed_selecting_on_crop_validation",
            "epochs": len(history),
            "default_changed": False,
        },
        exclusive=False,
    )


def calibrate():
    p = checked()
    fitted = json.loads((OUT / "fit-completed.json").read_text())
    data = json.loads((OUT / "dataset/valid/_annotations.coco.json").read_text())
    annotations = defaultdict(list)
    for row in data["annotations"]:
        x, y, w, h = row["bbox"]
        annotations[row["image_id"]].append([x, y, x + w, y + h])
    all_results = {}
    candidates = [
        ("initial", p["initial"]["checkpoint"], p["initial"]["sha256"], 0),
        *[(str(e["epoch"]), e["checkpoint"], e["sha256"], e["epoch"]) for e in fitted["epochs"]],
    ]
    torch.set_num_threads(4)
    for name, path, checksum, epoch in candidates:
        if sha256_file(Path(path)) != checksum:
            raise ValueError("Exported model changed before crop selection")
        config = replace(
            detector_config(p), checkpoint_path=path, threshold=0.35, class_thresholds={0: 0.35}
        )
        detector = RFDETRDetector(config)
        thresholds = [0.35] if name == "initial" else [0.35, 0.45, 0.55, 0.65]
        counts = {
            str(t): Counter(
                TP=0, FP=0, FN=0, tiny_total=0, tiny_matched=0, overlap_total=0, overlap_matched=0
            )
            for t in thresholds
        }
        for image in data["images"]:
            pixels = cv2.imread(str(OUT / "dataset/valid" / image["file_name"]))
            rows = class_aware_nms(
                detector.detect(
                    pixels,
                    frame_index=image["source_frame"],
                    timestamp_seconds=image["source_frame"] / 25,
                ),
                iou_threshold=0.4,
            )
            truth = np.array(annotations[image["id"]], float).reshape(-1, 4)
            overlap = bbox_iou_matrix(truth, truth)
            np.fill_diagonal(overlap, 0)
            tiny = truth[:, 3] - truth[:, 1] < 40
            crowded = overlap.max(axis=1) >= 0.1 if len(truth) else np.zeros(0, bool)
            for threshold in thresholds:
                selected = [r for r in rows if r.confidence >= threshold]
                boxes = [[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in selected]
                iou = bbox_iou_matrix(truth, boxes)
                a, b = linear_sum_assignment(np.where(iou >= 0.5, 1000 + iou, 0), maximize=True)
                matched = a[iou[a, b] >= 0.5]
                counts[str(threshold)].update(
                    TP=len(matched),
                    FP=len(selected) - len(matched),
                    FN=len(truth) - len(matched),
                    tiny_total=int(tiny.sum()),
                    tiny_matched=int(tiny[matched].sum()),
                    overlap_total=int(crowded.sum()),
                    overlap_matched=int(crowded[matched].sum()),
                )
        for values in counts.values():
            values["precision"] = values["TP"] / max(1, values["TP"] + values["FP"])
            values["recall"] = values["TP"] / max(1, values["TP"] + values["FN"])
        all_results[name] = {
            "checkpoint": path,
            "sha256": checksum,
            "epoch": epoch,
            "thresholds": dict(counts),
        }
        print("FOCUSED CROP SELECTION", name, json.dumps(dict(counts)), flush=True)
        del detector
        torch.cuda.empty_cache()
    base = all_results["initial"]["thresholds"]["0.35"]
    usable = [
        (result, float(t), values)
        for name, result in all_results.items()
        if name != "initial"
        for t, values in result["thresholds"].items()
        if values["precision"] >= base["precision"] - 0.005 and values["TP"] >= base["TP"]
    ]
    if usable:
        chosen, threshold, _ = max(
            usable, key=lambda v: (v[2]["TP"], v[2]["precision"], -v[0]["epoch"], v[1])
        )
    else:
        chosen, threshold = all_results[str(p["training"]["epochs"])], 0.35
    write(
        OUT / "crop-selection.json",
        {
            "results": all_results,
            "guard_passed": bool(usable),
            "precision_floor": base["precision"] - 0.005,
            "selection_only_crop_validation": True,
        },
    )
    write(
        OUT / "candidate.json",
        {
            "checkpoint": chosen["checkpoint"],
            "sha256": chosen["sha256"],
            "epoch": chosen["epoch"],
            "threshold": threshold,
            "crop_guard_passed": bool(usable),
            "both_video_results_used_for_selection": False,
            "fit_receipt_sha256": sha256_file(OUT / "fit-completed.json"),
        },
    )
    print(
        "FOCUSED CHECKPOINT SELECTED", chosen["epoch"], threshold, "guard", bool(usable), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit", "select"])
    {"prepare": prepare, "fit": fit, "select": calibrate}[parser.parse_args().stage]()
