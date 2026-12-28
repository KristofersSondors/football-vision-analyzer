"""Isolated night-to-day neural ReID-head pilot, with no detector or runtime promotion.

Uses existing optional BoxMOT research code (AGPL) and local OSNet weights only.
Frozen backbone/BN, trained descriptor FC head; same architecture and preprocessing.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/reid-head-pilot-v1"
CORPUS = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x0_25_msmt17.pt"
NIGHT_VIDEO = Path("data/local/117092.mp4")
NIGHT_LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"


def clean_crop_indices(rows: np.ndarray, *, minimum_height=28, maximum_ioa=0.25):
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] < 6 or not np.isfinite(rows[:, :6]).all():
        raise ValueError("Expected finite MOT rows")
    if not len(rows):
        return []
    boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
    if (rows[:, 4:6] <= 0).any():
        raise ValueError("Nonpositive crop geometry")
    intersection = np.prod(
        np.maximum(
            0,
            np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
            - np.maximum(boxes[:, None, :2], boxes[None, :, :2]),
        ),
        axis=2,
    )
    ioa = intersection / (rows[:, 4] * rows[:, 5])[:, None]
    np.fill_diagonal(ioa, 0)
    return np.flatnonzero(
        (rows[:, 5] >= minimum_height) & (rows[:, 4] >= 6) & (ioa.max(axis=1) <= maximum_ioa)
    ).tolist()


def triplet_loss(features, labels):
    distance = (1 - features @ features.T).clamp(min=0)
    same = labels[:, None] == labels[None, :]
    positive = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    negative = ~same
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        raise ValueError("Metric batches need positive and negative identities")
    farthest = distance.masked_fill(~positive, -1).max(1).values
    nearest = distance.masked_fill(~negative, 3).min(1).values
    return F.relu(farthest[valid] - nearest[valid] + 0.2).mean()


def retrieval(gallery, gallery_ids, query, query_ids):
    identities = sorted(set(gallery_ids.tolist()))
    if not set(query_ids.tolist()) <= set(identities):
        raise ValueError("Query identity missing from gallery")
    prototypes = F.normalize(
        torch.stack([gallery[gallery_ids == i].mean(0) for i in identities]), dim=1
    )
    similarity = query @ prototypes.T
    predicted = torch.tensor(identities, device=query.device)[similarity.argmax(1)]
    correct = predicted == query_ids
    per_id = {
        str(i): float(correct[query_ids == i].float().mean())
        for i in identities
        if (query_ids == i).any()
    }
    return {
        "rank1": float(correct.float().mean()),
        "macro_rank1": float(np.mean(list(per_id.values()))),
        "correct": int(correct.sum()),
        "queries": len(query_ids),
        "gallery_crops": len(gallery_ids),
        "identities": len(identities),
        "per_identity_rank1": per_id,
    }


def load_backend():
    for folder in [
        ROOT / "outputs/dependencies/reid-runtime",
        ROOT / "outputs/dependencies/BoxMOT",
    ]:
        if not folder.is_dir():
            raise ValueError("Optional local research dependencies missing")
        sys.path.insert(0, str(folder))
    from boxmot.reid.backends.pytorch_backend import PyTorchBackend

    if (
        not WEIGHTS.is_file()
        or sha256_file(WEIGHTS)
        != "cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18"
    ):
        raise ValueError("Local pretrained weight provenance changed")
    if not torch.cuda.is_available():
        raise RuntimeError("This bounded pilot requires the local GPU, no cloud fallback")
    return PyTorchBackend(WEIGHTS, torch.device("cuda:0"), half=False, preprocess="resize")


def early_features(model, tensor):
    result = model.maxpool(model.conv1(tensor))
    result = model.conv2(result)
    if model.use_intermediate_pools:
        result = model.pool2(result)
    result = model.conv3(result)
    if model.use_intermediate_pools:
        result = model.pool3(result)
    return result


def pool_features(backend, video, labels, frames, *, clean, flip, feature_stage="pooled"):
    if feature_stage not in {"pooled", "early"}:
        raise ValueError("Unknown feature cache stage")
    data = np.loadtxt(labels, delimiter=",")
    capture = cv2.VideoCapture(str(video))
    pooled, identities, lineage = [], [], []
    try:
        for number, frame in enumerate(frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Feature extraction frame seek mismatch")
            rows = data[data[:, 0] == frame]
            selected = clean_crop_indices(rows) if clean else list(range(len(rows)))
            rows = rows[selected]
            boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
            if not len(rows):
                continue
            tensor = backend.get_crops(boxes, image)
            if flip:
                tensor = torch.cat([tensor, tensor.flip(3)])
            with torch.inference_mode():
                values = (
                    early_features(backend.model, tensor)
                    if feature_stage == "early"
                    else backend.model.global_avgpool(
                        backend.model.forward_features(tensor)
                    ).flatten(1)
                )
            pooled.extend(values.float().cpu().numpy())
            identities.extend(rows[:, 1].astype(int).tolist() * (2 if flip else 1))
            for mirrored in [False, True] if flip else [False]:
                lineage.extend(
                    {
                        "frame": frame,
                        "publisher_id": int(row[1]),
                        "bbox_xywh": row[2:6].tolist(),
                        "mirrored": mirrored,
                    }
                    for row in rows
                )
            if number % 15 == 0:
                print(f"Feature extraction {video.name} {number}/{len(frames)}", flush=True)
    finally:
        capture.release()
    return np.asarray(pooled), np.asarray(identities), lineage


def main():
    OUT.mkdir(exist_ok=False)
    approved = CORPUS / "118575/alignment/visual-review.json"
    source_manifest = CORPUS / "118575/alignment/manifest.json"
    if not approved.is_file():
        raise ValueError("Validate and visually inspect the paired day clip before training")
    review = json.loads(approved.read_text())
    if review["source_manifest_sha256"] != sha256_file(source_manifest):
        raise ValueError("Day alignment record changed after visual review")
    source = json.loads(source_manifest.read_text())
    day_video, day_labels = Path(source["video"]), Path(source["labels"])
    original_import = json.loads((NIGHT_LABELS.parent / "import-manifest.json").read_text())
    for path, checksum in [
        (day_video, source["video_sha256"]),
        (day_labels, source["labels_sha256"]),
        (NIGHT_VIDEO, original_import["video_sha256"]),
        (NIGHT_LABELS, original_import["labels_sha256"]),
    ]:
        if sha256_file(path) != checksum:
            raise ValueError("Source hashes differ from imported alignment/provenance")
    train_frames = list(range(1000, 1500, 25)) + list(range(3500, 4000, 25))
    gallery_frames, query_frames = list(range(0, 1500, 50)), list(range(4500, 6000, 50))
    plan = {
        "started_at": datetime.now(UTC).isoformat(),
        "seed": 821,
        "epochs": 2,
        "steps_per_epoch": 60,
        "train_match": "117092",
        "validation_match": "118575",
        "reserved_matches": ["118576", "118577"],
        "split_revision": "For this isolated pilot only, 118575 changes from intended future train "
        "to validation BEFORE fitting or retrieval inspection, due video availability. "
        "No existing pool or split registry changes. 118576/118577 are not used.",
        "train_frames": train_frames,
        "gallery_frames": gallery_frames,
        "query_frames": query_frames,
        "clean_train_gate": {
            "minimum_height": 28,
            "minimum_width": 6,
            "maximum_other_player_ioa": 0.25,
        },
        "augmentation": "original and horizontal mirror only; no synthetic identities or hidden-player predictions",
        "model": "osnet_x0_25",
        "input": [256, 128],
        "preprocess": "BGR->RGB, cv2 linear resize, ImageNet mean/std",
        "trainable": "descriptor fc parameters only; convolutional backbone, BN running stats and old classifier frozen",
        "loss": "cosine prototype cross-entropy scale16 + batch-hard cosine triplet margin0.2 + 0.2 teacher cosine anchor",
        "optimizer": {"name": "AdamW", "lr": 0.0003, "weight_decay": 0.0001},
        "batch": {"identities": 8, "images_per_identity": 4},
        "selection": "Best macro-rank1 over two epochs; at least +0.02 macro-rank1 for a tracking follow-up. "
        "No runtime promotion on retrieval alone.",
        "source_manifest_sha256": sha256_file(source_manifest),
        "base_weights_sha256": sha256_file(WEIGHTS),
        "source_code_sha256": sha256_file(Path(__file__)),
        "limits": "Two-game pilot, not broad football generalization, not tracking accuracy. "
        "Validation footage was previously exposed to ball work, but not used to fit this ReID head. "
        "Optional AGPL research implementation; review commercial deployment separately.",
    }
    (OUT / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    torch.manual_seed(821)
    np.random.seed(821)
    torch.set_num_threads(4)
    backend = load_backend()
    model = backend.model
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("fc."))
    model.eval()  # Freeze all BN running statistics, including the FC neck.
    train, train_ids, train_lineage = pool_features(
        backend, NIGHT_VIDEO, NIGHT_LABELS, train_frames, clean=True, flip=True
    )
    gallery, gallery_ids, gallery_lineage = pool_features(
        backend, day_video, day_labels, gallery_frames, clean=False, flip=False
    )
    query, query_ids, query_lineage = pool_features(
        backend, day_video, day_labels, query_frames, clean=False, flip=False
    )
    np.savez_compressed(
        OUT / "frozen-backbone-features.npz",
        train=train,
        train_ids=train_ids,
        gallery=gallery,
        gallery_ids=gallery_ids,
        query=query,
        query_ids=query_ids,
    )
    (OUT / "crop-lineage.json").write_text(
        json.dumps({"train": train_lineage, "gallery": gallery_lineage, "query": query_lineage})
    )
    counts = Counter(train_ids.tolist())
    usable = sorted(i for i, count in counts.items() if count >= 8)
    if len(usable) < 8:
        raise ValueError("Too few clean training identities for balanced metric batches")
    pid_index = {i: n for n, i in enumerate(usable)}
    groups = {pid_index[i]: np.flatnonzero(train_ids == i) for i in usable}
    device = torch.device("cuda:0")
    train_t, gallery_t, query_t = [
        torch.as_tensor(x, device=device) for x in (train, gallery, query)
    ]
    gallery_id_t, query_id_t = [torch.as_tensor(x, device=device) for x in (gallery_ids, query_ids)]
    with torch.no_grad():
        teacher = F.normalize(model.fc(train_t), dim=1).detach()
        baseline = retrieval(
            F.normalize(model.fc(gallery_t), dim=1),
            gallery_id_t,
            F.normalize(model.fc(query_t), dim=1),
            query_id_t,
        )
    print("BASELINE RETRIEVAL", baseline["macro_rank1"], flush=True)
    prototype = nn.Linear(512, len(usable), bias=False).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.fc.parameters() if p.requires_grad] + list(prototype.parameters()),
        lr=0.0003,
        weight_decay=0.0001,
    )
    rng = np.random.default_rng(821)
    reports = []
    started = time.perf_counter()
    for epoch in range(1, 3):
        losses = []
        for step in range(60):
            chosen = rng.choice(list(groups), size=8, replace=False)
            indices = np.concatenate(
                [rng.choice(groups[int(i)], size=4, replace=False) for i in chosen]
            )
            identities = torch.as_tensor(np.repeat(chosen, 4), device=device)
            index = torch.as_tensor(indices, device=device)
            features = F.normalize(model.fc(train_t[index]), dim=1)
            logits = 16 * features @ F.normalize(prototype.weight, dim=1).T
            loss = (
                F.cross_entropy(logits, identities)
                + triplet_loss(features, identities)
                + 0.2 * (1 - (features * teacher[index]).sum(1)).mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite metric-training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.fc.parameters() if p.requires_grad], 5)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 20 == 0:
                print(
                    f"Local ReID head epoch {epoch}/2 step {step}/60 loss {loss.item():.4f}",
                    flush=True,
                )
        with torch.no_grad():
            result = retrieval(
                F.normalize(model.fc(gallery_t), dim=1),
                gallery_id_t,
                F.normalize(model.fc(query_t), dim=1),
                query_id_t,
            )
        checkpoint = OUT / f"osnet_x0_25_football-head-epoch{epoch}.pt"
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "num_classes": model.classifier.out_features,
                "model_name": "osnet_x0_25",
                "preprocess": "resize",
            },
            checkpoint,
        )
        reports.append(
            {
                "epoch": epoch,
                "mean_loss": float(np.mean(losses)),
                "retrieval": result,
                "checkpoint": str(checkpoint),
                "sha256": sha256_file(checkpoint),
            }
        )
        (OUT / "progress.json").write_text(
            json.dumps({"baseline": baseline, "epochs": reports}, indent=2)
        )
        print("VALIDATION", epoch, result["macro_rank1"], flush=True)
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), base_state[k])]
    if not changed or any(not k.startswith("fc.") for k in changed):
        raise ValueError("Model update escaped the declared descriptor-head scope")
    best = max(reports, key=lambda r: r["retrieval"]["macro_rank1"])
    report = {
        "baseline": baseline,
        "epochs": reports,
        "best_epoch": best["epoch"],
        "eligible_for_tracking_followup": best["retrieval"]["macro_rank1"]
        >= baseline["macro_rank1"] + 0.02,
        "train_crop_views": len(train),
        "train_original_crops": len(train) // 2,
        "trained_identity_count": len(usable),
        "updated_tensors": changed,
        "frozen_backbone_and_BN_buffers_unchanged": True,
        "seconds_training_head": time.perf_counter() - started,
        "selected_runtime_changed": False,
        "detector_or_ball_weights_changed": False,
        "limits": plan["limits"],
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "baseline_macro_rank1": baseline["macro_rank1"],
                "best_macro_rank1": best["retrieval"]["macro_rank1"],
                "eligible_for_tracking_followup": report["eligible_for_tracking_followup"],
                "updated_tensors": changed,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
