"""Matched publisher-box/control versus real-detector-crop visual identity training."""

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from expanded_player_detector import OUT as CAMPAIGN
from expanded_player_detector import ROOT, write
from expanded_player_detector import plan as detector_plan
from run_player_reid_head_pilot import retrieval, triplet_loss
from torch import nn
from torch.nn import functional as F

from football_vision.common.config import load_config
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file
from football_vision.tracking.sportsreid import load_sports_backend
from football_vision.training.configuration_integrity import json_configuration_matches
from football_vision.training.detector_identity_sampling import appearance_hard_batch
from football_vision.training.expanded_players import unambiguous_identity_matches

OUT = CAMPAIGN / "identity"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x1_0_sportsreid.pt"


def prepare():
    parent = detector_plan()
    if not (CAMPAIGN / "dataset-verification.json").exists():
        raise ValueError("Expanded publisher dataset needs provenance verification")
    OUT.mkdir(exist_ok=False)
    sources = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/training/detector_identity_sampling.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        sources[relative.as_posix()] = sha256_file(path)
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    config = replace(config, detector=replace(config.detector, tiled_class_ids=[]))
    write(
        OUT / "locked-plan.json",
        {
            "source_sha256": sources,
            "weights": str(WEIGHTS),
            "weights_sha256": sha256_file(WEIGHTS),
            "detector_pipeline": config.to_dict(),
            "detector_dataset_ledger_sha256": sha256_file(CAMPAIGN / "dataset-ledger.json"),
            "sources": {k: v["split"] for k, v in parent["sources"].items()},
            "mining": "Baseline COCO RF-DETR Small at896/.35 on actual 1280x768 training/validation JPEG contexts, no GT boxes supplied to detector. Mutual-best IoU>=.5 and runner margin>=.15 against publisher boxes for TRAINING labels only. At most one highest-confidence actual predicted crop per match/frame/player. Ambiguous/undetected players omitted, not invented. No additional tiling; native contexts already preserve detail. 132831 and 118577 excluded.",
            "training": {
                "epochs": 20,
                "steps_per_epoch": 200,
                "seed": 20261029,
                "identities_per_batch": 8,
                "distinct_moments_per_identity": 4,
                "lr_spatial": 1e-5,
                "lr_neck": 5e-5,
                "weight_decay": 1e-4,
                "teacher_anchor_weight": 0.25,
            },
            "arms": ["publisher-crop-control", "detector-crop"],
            "protocol": "Both arms use the same admitted match/frame/player rows, hard-appearance identities, four distinct source frames each and horizontal-flip draws. Equal match update counts. Train actual conv3/conv4/conv5/fc; earlier backbone and all BN statistics fixed. Eight people: one random anchor plus its three nearest original-descriptor identities and four random people. Hard appearance is not assumed same-team ground truth. Prototype CEscale16 + cosine triplet + teacher anchor. No repeated blur corruption.",
            "validation": "118575 only. Source frames<2000 gallery and >=2000 query. Same actual-detector crops for both models; never fit validation. Best rank1 retrieval epoch among20, earliest tie, chosen before prospective 132831. Compare all runtime arms on identical measured detections with full BoT-SORT appearance association, not just the former weak-edge veto.",
            "limits": parent["limits"]
            + " Optional AGPL research encoder; commercial deployment licensing remains separate. Crops derive from JPEG95 source contexts, not lossless source video bytes. No fully-hidden or team/role visibility labels invented.",
        },
    )


def plan():
    parent = detector_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Frozen identity-training implementation changed")
    if record["detector_dataset_ledger_sha256"] != sha256_file(CAMPAIGN / "dataset-ledger.json"):
        raise ValueError("Detector contexts changed")
    return parent, record


def mine(parent, record):
    # Reconstruct the explicit inference config without relying on mutable defaults.
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    config = replace(config, detector=replace(config.detector, tiled_class_ids=[]))
    if not json_configuration_matches(config.to_dict(), record["detector_pipeline"]):
        raise ValueError("Locked source detector configuration differs")
    torch.set_num_threads(4)
    target = OUT / "mining"
    target.mkdir(exist_ok=False)
    detector = RFDETRDetector(config.detector)
    selected = {}
    counts = {"source_contexts": 0, "actual_detections": 0, "unambiguous_candidates": 0}
    with (target / "raw.jsonl").open("x", encoding="utf-8") as stream:
        for split in ["train", "valid"]:
            data = json.loads((CAMPAIGN / "dataset" / split / "_annotations.coco.json").read_text())
            by_image = {}
            for annotation in data["annotations"]:
                by_image.setdefault(annotation["image_id"], []).append(annotation)
            for index, spec in enumerate(data["images"]):
                path = CAMPAIGN / "dataset" / split / spec["file_name"]
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError("Missing frozen training context")
                frame = spec["source_frame"]
                rows = detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                truth = np.asarray(
                    [
                        [frame, v["source_track_id"], *v["bbox"]]
                        for v in by_image.get(spec["id"], [])
                    ],
                    float,
                ).reshape(-1, 6)
                boxes = np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows], float
                ).reshape(-1, 4)
                matches = unambiguous_identity_matches(boxes, truth)
                stream.write(
                    json.dumps(
                        {
                            "path": str(path.relative_to(CAMPAIGN)),
                            "frame": frame,
                            "match": spec["source_match"],
                            "predictions": [d.to_dict() for d in rows],
                        }
                    )
                    + "\n"
                )
                counts["source_contexts"] += 1
                counts["actual_detections"] += len(rows)
                counts["unambiguous_candidates"] += len(matches)
                for pred_index, identity, iou in matches:
                    prediction = rows[pred_index]
                    gt = truth[truth[:, 1] == identity][0, 2:6]
                    x, y, w, h = gt
                    key = (spec["source_match"], frame, identity)
                    item = {
                        "match": key[0],
                        "frame": frame,
                        "publisher_id": identity,
                        "split": split,
                        "image": str(path.relative_to(CAMPAIGN)),
                        "image_sha256": sha256_file(path),
                        "predicted_xyxy": boxes[pred_index].tolist(),
                        "publisher_xyxy": [x, y, x + w, y + h],
                        "confidence": prediction.confidence,
                        "iou": iou,
                        "detection_id": prediction.detection_id,
                        "role": "train"
                        if split == "train"
                        else "gallery"
                        if frame < 2000
                        else "query",
                    }
                    if key not in selected or item["confidence"] > selected[key]["confidence"]:
                        selected[key] = item
                if index % 100 == 0:
                    stream.flush()
                    print(
                        "PREDICTED CROP MINING", split, index, "/", len(data["images"]), flush=True
                    )
    lineage = sorted(
        selected.values(), key=lambda v: (v["role"], v["match"], v["image"], v["publisher_id"])
    )
    write(target / "lineage.json", lineage)
    write(
        target / "manifest.json",
        {
            **counts,
            "unique_player_moments": len(lineage),
            "raw_sha256": sha256_file(target / "raw.jsonl"),
            "lineage_sha256": sha256_file(target / "lineage.json"),
        },
    )
    print("MINING COMPLETE", counts, len(lineage), flush=True)


def pixels(parent, record):
    target = OUT / "pixels"
    target.mkdir(exist_ok=False)
    backend = load_sports_backend(
        weights=WEIGHTS,
        expected_sha256=record["weights_sha256"],
        dependency_root=ROOT / "outputs/dependencies",
    )
    torch.set_num_threads(4)
    rows = json.loads((OUT / "mining/lineage.json").read_text())
    count = len(rows)
    arrays = {
        arm: np.lib.format.open_memmap(
            target / f"{arm}.npy", mode="w+", dtype="uint8", shape=(count, 3, 256, 128)
        )
        for arm in ["publisher", "detector"]
    }

    @lru_cache(maxsize=4)
    def image_at(relative):
        image = cv2.imread(str(CAMPAIGN / relative))
        if image is None:
            raise ValueError("Frozen source JPEG missing")
        return image

    for index, row in enumerate(rows):
        image = image_at(row["image"])
        for name, box in [
            ("publisher", row["publisher_xyxy"]),
            ("detector", row["predicted_xyxy"]),
        ]:
            normalised = backend.get_crops(np.asarray([box], np.float32), image)
            rgb = (
                ((normalised * backend.std_array + backend.mean_array) * 255)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
            arrays[name][index] = rgb[0].cpu().numpy()
        if index % 1000 == 0:
            print("REAL CROP PIXELS", index, "/", count, flush=True)
    manifests = {}
    for name, values in arrays.items():
        values.flush()
        teacher = np.lib.format.open_memmap(
            target / f"{name}-teacher.npy", mode="w+", dtype="float32", shape=(count, 512)
        )
        with torch.no_grad():
            for start in range(0, count, 64):
                rgb = (
                    torch.as_tensor(np.array(values[start : start + 64]), device="cuda").float()
                    / 255
                )
                descriptor = backend.model.fc(
                    backend.model.global_avgpool(
                        backend.model.forward_features(
                            (rgb - backend.mean_array) / backend.std_array
                        )
                    ).flatten(1)
                )
                teacher[start : start + 64] = F.normalize(descriptor, dim=1).cpu().numpy()
        teacher.flush()
        manifests[name] = {
            "pixels_sha256": sha256_file(target / f"{name}.npy"),
            "teacher_sha256": sha256_file(target / f"{name}-teacher.npy"),
        }
    write(
        target / "manifest.json",
        {
            "rows": count,
            "arrays": manifests,
            "lineage_sha256": sha256_file(OUT / "mining/lineage.json"),
            "counts": {
                role: sum(r["role"] == role for r in rows) for role in ["train", "gallery", "query"]
            },
            "matches": {
                m: len({r["frame"] for r in rows if r["match"] == m})
                for m in sorted({r["match"] for r in rows})
            },
        },
    )


def train(parent, record):
    target = OUT / "training"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = load_sports_backend(
        weights=WEIGHTS,
        expected_sha256=record["weights_sha256"],
        dependency_root=ROOT / "outputs/dependencies",
    )
    model, device = backend.model, torch.device("cuda")
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    manifest = json.loads((OUT / "pixels/manifest.json").read_text())
    for arm, checks in manifest["arrays"].items():
        for file, key in [
            (f"{arm}.npy", "pixels_sha256"),
            (f"{arm}-teacher.npy", "teacher_sha256"),
        ]:
            if sha256_file(OUT / "pixels" / file) != checks[key]:
                raise ValueError("Frozen identity pixels or descriptors changed")
    lineage = json.loads((OUT / "mining/lineage.json").read_text())
    labels = np.asarray([r["publisher_id"] - 1 for r in lineage])
    frames = np.asarray([r["frame"] for r in lineage])
    pools = {
        m: np.asarray(
            [i for i, r in enumerate(lineage) if r["role"] == "train" and r["match"] == m]
        )
        for m, s in record["sources"].items()
        if s == "train"
    }
    classes = {match: np.unique(labels[indices]) for match, indices in pools.items()}
    dense_labels = {
        match: np.searchsorted(classes[match], labels[indices]) for match, indices in pools.items()
    }
    gallery, query = [
        np.asarray([i for i, r in enumerate(lineage) if r["role"] == role])
        for role in ["gallery", "query"]
    ]
    unsupported_query = query[~np.isin(labels[query], labels[gallery])]
    query = query[np.isin(labels[query], labels[gallery])]
    if len(query) == 0 or len(np.unique(labels[query])) < 2:
        raise ValueError("No meaningful supported validation retrieval population")
    rgb = {
        arm: np.load(OUT / "pixels" / f"{arm}.npy", mmap_mode="r")
        for arm in ["publisher", "detector"]
    }
    teacher = {
        arm: np.load(OUT / "pixels" / f"{arm}-teacher.npy", mmap_mode="r")
        for arm in ["publisher", "detector"]
    }
    settings = record["training"]

    def descriptor(values):
        normalised = (values.float() / 255 - backend.mean_array) / backend.std_array
        return F.normalize(
            model.fc(model.global_avgpool(model.forward_features(normalised)).flatten(1)), dim=1
        )

    def embed(indices):
        with torch.no_grad():
            return torch.cat(
                [
                    descriptor(
                        torch.as_tensor(
                            np.array(rgb["detector"][indices[i : i + 64]]), device=device
                        )
                    )
                    for i in range(0, len(indices), 64)
                ]
            )

    def validate():
        return retrieval(
            embed(gallery),
            torch.as_tensor(labels[gallery], device=device),
            embed(query),
            torch.as_tensor(labels[query], device=device),
        )

    baseline = validate()
    reports = {}
    for arm, pixel_name in [("publisher-crop-control", "publisher"), ("detector-crop", "detector")]:
        torch.manual_seed(settings["seed"])
        model.load_state_dict(base, strict=True)
        model.eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(("conv3.", "conv4.", "conv5.", "fc.")))
        prototypes = nn.ModuleDict(
            {m: nn.Linear(512, len(classes[m]), bias=False).to(device) for m in pools}
        )
        with torch.no_grad():
            for match, indices in pools.items():
                for local_identity, identity in enumerate(classes[match]):
                    selected = indices[labels[indices] == identity]
                    prototypes[match].weight[local_identity].copy_(
                        torch.as_tensor(
                            np.array(teacher["detector"][selected]).mean(0), device=device
                        )
                    )
        spatial = [
            p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")
        ]
        neck = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": spatial, "lr": settings["lr_spatial"]},
                {"params": neck + list(prototypes.parameters()), "lr": settings["lr_neck"]},
            ],
            weight_decay=settings["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=settings["epochs"], eta_min=1e-6
        )
        rng, flip_rng = (
            np.random.default_rng(settings["seed"]),
            np.random.default_rng(settings["seed"] + 1),
        )
        history, draw_hash = [], hashlib.sha256()
        best_correct, best_epoch, best_state = -1, 0, None
        started = time.perf_counter()
        for epoch in range(1, settings["epochs"] + 1):
            losses = []
            for step in range(settings["steps_per_epoch"]):
                match = list(pools)[step % len(pools)]
                candidates = pools[match]
                local, targets = appearance_hard_batch(
                    dense_labels[match],
                    frames[candidates],
                    teacher["detector"][candidates],
                    rng=rng,
                )
                indices = candidates[local]
                flips = flip_rng.random(len(indices)) < 0.5
                draw_hash.update(json.dumps([match, indices.tolist(), flips.tolist()]).encode())
                inputs = torch.as_tensor(np.array(rgb[pixel_name][indices]), device=device)
                inputs[torch.as_tensor(flips, device=device)] = inputs[
                    torch.as_tensor(flips, device=device)
                ].flip(-1)
                features = descriptor(inputs)
                target_ids = torch.as_tensor(targets, device=device)
                logits = 16 * F.linear(features, F.normalize(prototypes[match].weight, dim=1))
                anchor = torch.as_tensor(np.array(teacher[pixel_name][indices]), device=device)
                loss = (
                    F.cross_entropy(logits, target_ids)
                    + triplet_loss(features, target_ids)
                    + settings["teacher_anchor_weight"] * (1 - (features * anchor).sum(1)).mean()
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite visual learning loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(spatial + neck, 5)
                optimizer.step()
                losses.append(float(loss.detach()))
                if step % 50 == 0:
                    status = {
                        "status": "identity_training",
                        "arm": arm,
                        "epoch": epoch,
                        "epochs": settings["epochs"],
                        "step": step,
                        "steps_per_epoch": settings["steps_per_epoch"],
                        "loss": losses[-1],
                        "elapsed_seconds": time.perf_counter() - started,
                        "default_changed": False,
                    }
                    write(OUT / "status.json", status, exclusive=False)
                    print("IDENTITY CAMPAIGN", json.dumps(status), flush=True)
            validation = validate()
            history.append(
                {"epoch": epoch, "mean_loss": float(np.mean(losses)), "retrieval": validation}
            )
            write(target / f"{arm}-learning-curves.json", history, exclusive=False)
            if validation["correct"] > best_correct:
                best_correct, best_epoch = validation["correct"], epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if not k.startswith("classifier.")
                }
            scheduler.step()
            print(
                "IDENTITY VALIDATION",
                arm,
                epoch,
                validation["correct"],
                "/",
                validation["queries"],
                flush=True,
            )
        updated = [k for k, v in best_state.items() if not torch.equal(v, base[k])]
        if not any(k.startswith("conv3.") for k in updated) or any(
            not k.startswith(("conv3.", "conv4.", "conv5.", "fc."))
            or "running_" in k
            or "num_batches_tracked" in k
            for k in updated
        ):
            raise ValueError("Trainable visual layers or fixed BN contract failed")
        weights = target / f"osnet_x1_0-{arm}-selected.pt"
        torch.save(
            {
                "state_dict": best_state,
                "model_name": "osnet_x1_0",
                "num_classes": 1,
                "preprocess": "resize",
            },
            weights,
        )
        reports[arm] = {
            "weights": str(weights),
            "sha256": sha256_file(weights),
            "selected_epoch": best_epoch,
            "best_correct": best_correct,
            "queries": len(query),
            "updated_inference_tensors": updated,
            "training_seconds": time.perf_counter() - started,
            "sample_draws_sha256": draw_hash.hexdigest(),
        }
    if len({v["sample_draws_sha256"] for v in reports.values()}) != 1:
        raise ValueError("Matched controls did not share exact identity/frame/flip draws")
    write(
        OUT / "comparison.json",
        {
            "baseline": baseline,
            "arms": reports,
            "counts": manifest["counts"],
            "retrieval_population": {
                "queries_with_gallery": len(query),
                "queries_without_gallery": len(unsupported_query),
                "missing_gallery_publisher_ids": sorted(
                    {int(labels[i] + 1) for i in unsupported_query}
                ),
                "scope": "Identical supported query population for baseline and both arms. Missing-gallery cases are reported, not supplied guessed reference crops. All players remain in long tracking evaluation.",
            },
            "default_changed": False,
            "final_reserve_opened": False,
        },
    )
    write(
        OUT / "status.json",
        {"status": "identity_training_completed", "default_changed": False},
        exclusive=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "mine", "pixels", "train"])
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else {"mine": mine, "pixels": pixels, "train": train}[stage](
        *plan()
    )
