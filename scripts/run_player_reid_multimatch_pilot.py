"""Paired two-match head-only versus late-block ReID training on local GPU.

Validation match remains 118575, never used for fitting. Match 118577 remains a
reserved unopened final holdout. No runtime or ball-model promotion.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from run_player_reid_head_pilot import (
    CORPUS,
    NIGHT_LABELS,
    NIGHT_VIDEO,
    ROOT,
    WEIGHTS,
    load_backend,
    pool_features,
    retrieval,
    triplet_loss,
)
from torch import nn
from torch.nn import functional as F

from football_vision.training.integrity import sha256_file

OUT = ROOT / "outputs/player-tracking/reid-multimatch-pilot-v1"


def identity_keys(match, identities):
    return [f"{match}:{int(i)}" for i in identities]


def descriptor(model, features):
    features = model.conv5(model.conv4(features))
    features = model.global_avgpool(features).flatten(1)
    return F.normalize(model.fc(features), dim=1)


def embed_all(model, values):
    with torch.no_grad():
        return torch.cat([descriptor(model, values[i : i + 64]) for i in range(0, len(values), 64)])


def verify_review(match):
    folder = CORPUS / match / "alignment"
    manifest = folder / "manifest.json"
    review = json.loads((folder / "visual-review.json").read_text())
    record = json.loads(manifest.read_text())
    if sha256_file(manifest) != review["source_manifest_sha256"]:
        raise ValueError("Alignment manifest changed since visual review")
    for path, expected in [
        (record["video"], record["video_sha256"]),
        (record["labels"], record["labels_sha256"]),
    ]:
        if sha256_file(Path(path)) != expected:
            raise ValueError("Imported source checksum changed")
    return Path(record["video"]), Path(record["labels"]), sha256_file(manifest)


def main():
    OUT.mkdir(exist_ok=False)
    new_video, new_labels, train_manifest = verify_review("118576")
    val_video, val_labels, val_manifest = verify_review("118575")
    frames = list(range(1000, 1500, 25)) + list(range(3500, 4000, 25))
    gallery_frames, query_frames = list(range(0, 1500, 50)), list(range(4500, 6000, 50))
    plan = {
        "train_matches": ["117092", "118576"],
        "validation_match": "118575",
        "sealed_final_match": "118577",
        "split_revision": "Release 118576 from the unused auxiliary reserve into TRAINING before "
        "feature fitting or result inspection. 118575 remains validation. "
        "118577 final holdout is not downloaded, decoded, label-parsed or tuned on.",
        "reason": "Single-night training failed to transfer. Add a day training match and compare "
        "head-only against adapting final spatial blocks on identical data and compute budget.",
        "arms": {
            "head-only-two-games": ["fc."],
            "late-block-two-games": ["conv4.", "conv5.", "fc."],
        },
        "epochs": 2,
        "steps_per_epoch": 60,
        "seed": 821,
        "optimizer": {"name": "AdamW", "lr": 0.0003, "weight_decay": 0.0001},
        "batch": {"identities": 8, "images_per_identity": 4},
        "loss": "prototype CE scale16 + batch-hard cosine triplet margin0.2 + teacher cosine anchor0.2",
        "train_frames_per_match": frames,
        "gallery_frames": gallery_frames,
        "query_frames": query_frames,
        "clean_crop_filter": {
            "minimum_height": 28,
            "minimum_width": 6,
            "maximum_other_player_ioa": 0.25,
        },
        "augmentation": "original and horizontal flip; two views are not independent examples",
        "BN": "all running statistics frozen in eval mode in both arms",
        "selection": "Best validation macro-rank1 among two fixed epochs per arm; at least +0.02 "
        "over generic for a separately guarded tracking follow-up; no runtime promotion here.",
        "train_alignment_sha256": train_manifest,
        "validation_alignment_sha256": val_manifest,
        "base_weight_sha256": sha256_file(WEIGHTS),
        "previous_failed_pilot_sha256": sha256_file(
            ROOT / "outputs/player-tracking/reid-head-pilot-v1/comparison.json"
        ),
        "code_sha256": {
            p.name: sha256_file(p)
            for p in [Path(__file__), ROOT / "scripts/run_player_reid_head_pilot.py"]
        },
        "limits": "Match-disjoint, not guaranteed real-person-disjoint; two day clips share venue/camera "
        "and potentially participants. Validation was exposed to ball work, not used for fitting "
        "this ReID network. Retrieval is not tracking accuracy. Optional AGPL research dependency.",
    }
    (OUT / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    torch.manual_seed(821)
    torch.set_num_threads(4)
    backend = load_backend()
    model = backend.model.eval()
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    night, night_ids, night_lineage = pool_features(
        backend, NIGHT_VIDEO, NIGHT_LABELS, frames, clean=True, flip=True, feature_stage="early"
    )
    day, day_ids, day_lineage = pool_features(
        backend, new_video, new_labels, frames, clean=True, flip=True, feature_stage="early"
    )
    gallery, gallery_ids, gallery_lineage = pool_features(
        backend,
        val_video,
        val_labels,
        gallery_frames,
        clean=False,
        flip=False,
        feature_stage="early",
    )
    query, query_ids, query_lineage = pool_features(
        backend, val_video, val_labels, query_frames, clean=False, flip=False, feature_stage="early"
    )
    keys = identity_keys("117092", night_ids) + identity_keys("118576", day_ids)
    counts = Counter(keys)
    usable = sorted(k for k, n in counts.items() if n >= 8)
    indices_by_id = {
        i: np.asarray([j for j, key in enumerate(keys) if key == name])
        for i, name in enumerate(usable)
    }
    if len(usable) < 16:
        raise ValueError("Insufficient clean match-qualified identities")
    values = np.concatenate([night, day])
    np.savez_compressed(
        OUT / "early-feature-cache.npz",
        train=values,
        gallery=gallery,
        query=query,
        gallery_ids=gallery_ids,
        query_ids=query_ids,
    )
    (OUT / "crop-lineage.json").write_text(
        json.dumps(
            {
                "night_train": night_lineage,
                "day_train": day_lineage,
                "gallery": gallery_lineage,
                "query": query_lineage,
            }
        )
    )
    device = torch.device("cuda:0")
    train_t, gallery_t, query_t = [
        torch.as_tensor(x, device=device) for x in (values, gallery, query)
    ]
    gallery_id_t, query_id_t = [torch.as_tensor(x, device=device) for x in (gallery_ids, query_ids)]
    teacher = embed_all(model, train_t)
    baseline = retrieval(
        embed_all(model, gallery_t), gallery_id_t, embed_all(model, query_t), query_id_t
    )
    prior = json.loads(
        (ROOT / "outputs/player-tracking/reid-head-pilot-v1/comparison.json").read_text()
    )["baseline"]
    if baseline["correct"] != prior["correct"] or baseline["queries"] != prior["queries"]:
        raise ValueError(
            "Early-feature reconstruction did not reproduce the generic validation baseline"
        )
    print("TWO-MATCH GENERIC BASELINE", baseline["macro_rank1"], flush=True)
    arms_report = {}
    started = time.perf_counter()
    for arm, prefixes in plan["arms"].items():
        model.load_state_dict(base_state, strict=True)
        model.eval()
        torch.manual_seed(821)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(any(name.startswith(prefix) for prefix in prefixes))
        prototype = nn.Linear(512, len(usable), bias=False).to(device)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters + list(prototype.parameters()), lr=0.0003, weight_decay=0.0001
        )
        rng = np.random.default_rng(821)
        reports = []
        for epoch in range(1, 3):
            losses = []
            for step in range(60):
                chosen = rng.choice(list(indices_by_id), size=8, replace=False)
                indices = np.concatenate(
                    [rng.choice(indices_by_id[int(i)], size=4, replace=False) for i in chosen]
                )
                target = torch.as_tensor(np.repeat(chosen, 4), device=device)
                index = torch.as_tensor(indices, device=device)
                features = descriptor(model, train_t[index])
                logits = 16 * features @ F.normalize(prototype.weight, dim=1).T
                loss = (
                    F.cross_entropy(logits, target)
                    + triplet_loss(features, target)
                    + 0.2 * (1 - (features * teacher[index]).sum(1)).mean()
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite local ReID loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 5)
                optimizer.step()
                losses.append(float(loss.detach()))
                if step % 20 == 0:
                    print(arm, f"epoch {epoch}/2 step {step}/60 loss {loss.item():.4f}", flush=True)
            result = retrieval(
                embed_all(model, gallery_t), gallery_id_t, embed_all(model, query_t), query_id_t
            )
            folder = OUT / arm
            folder.mkdir(exist_ok=True)
            checkpoint = folder / f"osnet_x0_25_football-epoch{epoch}.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "num_classes": model.classifier.out_features,
                    "model_name": "osnet_x0_25",
                    "preprocess": "resize",
                },
                checkpoint,
            )
            changed = [
                k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), base_state[k])
            ]
            if not changed or any(
                not any(k.startswith(p) for p in prefixes)
                or "running_" in k
                or "num_batches_tracked" in k
                for k in changed
            ):
                raise ValueError("Trainable scope or frozen BN contract violated")
            reports.append(
                {
                    "epoch": epoch,
                    "mean_loss": float(np.mean(losses)),
                    "retrieval": result,
                    "checkpoint": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                    "updated_tensors": changed,
                }
            )
            print("VALIDATION", arm, epoch, result["macro_rank1"], flush=True)
            arms_report[arm] = reports
            (OUT / "progress.json").write_text(
                json.dumps({"baseline": baseline, "arms": arms_report}, indent=2)
            )
    candidates = [(arm, epoch) for arm, epochs in arms_report.items() for epoch in epochs]
    best_arm, best = max(candidates, key=lambda a: a[1]["retrieval"]["macro_rank1"])
    eligible = best["retrieval"]["macro_rank1"] >= baseline["macro_rank1"] + 0.02
    report = {
        "baseline": baseline,
        "arms": arms_report,
        "best_arm": best_arm,
        "best_epoch": best["epoch"],
        "eligible_for_tracking_followup": eligible,
        "best_checkpoint": best["checkpoint"],
        "best_checkpoint_sha256": best["sha256"],
        "train_identity_count": len(usable),
        "train_original_crops": len(values) // 2,
        "train_crop_views": len(values),
        "training_seconds": time.perf_counter() - started,
        "selected_runtime_changed": False,
        "ball_weights_or_reviewed_labels_changed": False,
        "final_holdout_opened": False,
        "limits": plan["limits"],
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "baseline_macro_rank1": baseline["macro_rank1"],
                "best_arm": best_arm,
                "best_macro_rank1": best["retrieval"]["macro_rank1"],
                "eligible_for_tracking_followup": eligible,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
