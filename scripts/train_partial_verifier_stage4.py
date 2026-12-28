"""Fixed four-epoch stage-4 fine-tuning; approved training only, no defaults changed."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import train_partial_verifier_trial as preparation
from torch import nn
from torchvision.models import resnet18

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.partial_ball_verifier import PartialBallFeatures
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.partial_verifier import partial_sample_weights
from football_vision.training.review import _write_json_atomic

ROOT = preparation.ROOT
OUT = ROOT / "outputs/training-experiments/partial-verifier-stage4-20261026-v1"


def evaluate(encoder, state):
    results = {}
    runtime = ROOT / "outputs/experiments/precision-detail-runtime-20261026-v2"
    for name in ("chelsea140", "external243"):
        prior = read_json(runtime / name / "report.json")
        specialist = read_json(ROOT / f"outputs/training-experiments/contact-focus-20261026-v1/epoch-2/{name}/report.json")
        if prior["annotation_sha256"] != specialist["annotation_sha256"]:
            raise ValueError("Evaluation labels differ")
        for report in (prior, specialist):
            for key in ("annotation", "prediction"):
                if sha256_file(Path(report[f"{key}_file"])) != report[f"{key}_sha256"]:
                    raise ValueError("Evaluation input changed")
        labels = Path(prior["annotation_file"])
        coco = read_json(labels)
        primary = read_json(Path(prior["prediction_file"]))
        occupied = {p["image_id"] for p in primary}
        props = [p for p in read_json(Path(specialist["prediction_file"]))
                 if p["score"] >= .5 and p["image_id"] not in occupied]
        rows = preparation.score_rows(encoder, {"stage4": state}, labels.parent, coco, props)["stage4"]
        selected = list(primary)
        groups = defaultdict(list)
        for row in rows:
            if row["partial_verifier_score"] >= .5:
                groups[row["image_id"]].append(row)
        for choices in groups.values():
            best = max(choices, key=lambda p: p["score"])
            if all(box_iou(best["bbox"], p["bbox"]) >= .25 for p in choices):
                selected.append(dict(best, contact_specialist=True))
        _write_json_atomic(OUT / f"{name}-scored.json", rows)
        _write_json_atomic(OUT / f"{name}-selected.json", selected)
        metrics = evaluate_ball_predictions(coco, selected, thresholds=[.5])["best"]
        results[name] = {"baseline": prior["best"], "candidate": metrics}
        print(name, {k: metrics[k] for k in ("true_positives", "false_positives", "false_negatives")},
              "partial", metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"], flush=True)
    directory = ROOT / "data/external/soccersum-research-evaluation-v1/coco/valid"
    coco = read_json(directory / "_annotations.coco.json")
    coco["images"] = [im for im in coco["images"] if not im["source_sequence"].startswith("2021-")]
    ids = {im["id"] for im in coco["images"]}
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    props = read_json(ROOT / "outputs/training-experiments/approved-crop-verifier-paint-v2/soccersum2022-2023-evaluation500.runtime-scored.json")
    props = [p for p in props if p["image_id"] in ids]
    rows = preparation.score_rows(encoder, {"stage4": state}, directory, coco, props)["stage4"]
    selected = [p for p in rows if p["partial_verifier_score"] >= .5]
    hazards = [dict(o, kind="penalty_mark") for o in read_json(ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json")
               if o["source_class_id"] == 5]
    results["paint500_cached_proposal_screen"] = {"matches": summarize_published_box_matches(coco, selected),
        "confusers": audit_ball_confusers(coco, selected, hazards)}
    _write_json_atomic(OUT / "paint500-scored.json", rows)
    print("paint500", results["paint500_cached_proposal_screen"]["confusers"]["false_object_overlap_counts"], flush=True)
    _write_json_atomic(OUT / "evaluation.json", results)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    preparation.OUT = OUT
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = {"initial_dual_head_sha256": sha256_file(ROOT / "outputs/training-experiments/partial-verifier-20261026-v1/dual_balanced.pt"),
        "backbone_sha256": preparation.BACKBONE_SHA, "epochs": 4, "samples_per_epoch": 1536,
        "batch_size_pairs": 16, "learning_rate_stage4": 1e-5, "learning_rate_head": .001,
        "group_masses": preparation.MASSES, "seed": 42, "batchnorm_running_stats_frozen": True,
        "augmentation": "Paired random brightness .85..1.15; 20% mild blur. Native tight/context crop geometry unchanged.",
        "evaluation": "Fixed >=.5 detector and verifier; no threshold search, no epoch selection. Same no-extra-FP and no-paint-increase gates as preceding experiment.",
        "protected_code": {p: sha256_file(ROOT / p) for p in ("scripts/train_partial_verifier_trial.py",
            "scripts/train_partial_verifier_stage4.py", "src/football_vision/detection/partial_ball_verifier.py",
            "src/football_vision/training/partial_verifier.py")},
        "test_opened": False, "default_changed": False, "device": device}
    _write_json_atomic(OUT / "policy.json", policy)
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "prepare_train_only_crops", "device": device})
    pairs, records = preparation.make_training_pairs()
    pixels = np.stack(pairs)
    del pairs
    targets = torch.tensor([r["target"] for r in records], dtype=torch.float32, device=device)
    weights = partial_sample_weights(records, preparation.MASSES)
    original = torch.load(preparation.BACKBONE, map_location="cpu", weights_only=True)
    if sha256_file(preparation.BACKBONE) != preparation.BACKBONE_SHA:
        raise ValueError("Backbone changed")
    model = resnet18(weights=None)
    model.load_state_dict(original)
    model.fc = nn.Identity()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.layer4.parameters():
        parameter.requires_grad_(True)
    model.eval().to(device)
    head_state = torch.load(ROOT / "outputs/training-experiments/partial-verifier-20261026-v1/dual_balanced.pt",
                            map_location="cpu", weights_only=True)
    head = nn.Linear(1024, 1).to(device)
    head.load_state_dict({"weight": head_state["weight"], "bias": head_state["bias"]})
    feature_mean, feature_std = (head_state[key].to(device) for key in ("mean", "std"))
    pixel_mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    pixel_std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    optimizer = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 1e-5},
                                  {"params": head.parameters(), "lr": .001}], weight_decay=.01)
    losses = []
    for epoch in range(4):
        generator = torch.Generator().manual_seed(42 + epoch * 1000)
        indices = torch.multinomial(weights, 1536, replacement=True, generator=generator)
        total = 0.
        for start in range(0, len(indices), 16):
            batch_ids = indices[start:start + 16]
            batch = pixels[batch_ids.numpy()].copy()
            brightness = float(rng.uniform(.85, 1.15))
            if rng.random() < .2:
                batch = np.stack([[cv2.GaussianBlur(p, (3, 3), .6) for p in pair] for pair in batch])
            rgb = batch.reshape(-1, 96, 96, 3)[..., ::-1].copy()
            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().to(device) / 255
            x = (x * brightness).clamp(0, 1)
            optimizer.zero_grad()
            features = model((x - pixel_mean) / pixel_std).reshape(-1, 1024)
            logits = head((features - feature_mean) / feature_std).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets[batch_ids.to(device)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.layer4.parameters(), *head.parameters()], 1.)
            optimizer.step()
            total += float(loss.detach())
        losses.append({"epoch": epoch + 1, "sampled_training_loss": total / 96})
        _write_json_atomic(OUT / "training-loss.json", losses)
        _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fine_tune_stage4", "completed_epochs": epoch + 1})
        print("epoch", epoch + 1, losses[-1], flush=True)
    original.update({key: value.detach().cpu() for key, value in model.state_dict().items()})
    torch.save(original, OUT / "resnet18-stage4.pt")
    state = {"weight": head.weight.detach().cpu(), "bias": head.bias.detach().cpu(),
             "mean": feature_mean.cpu(), "std": feature_std.cpu()}
    torch.save(state, OUT / "dual-head.pt")
    del model, head, optimizer, pixels
    if device == "cuda":
        torch.cuda.empty_cache()
    for path, digest in policy["protected_code"].items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Training code changed during run")
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fixed_development_and_paint_checks"})
    encoder = PartialBallFeatures(OUT / "resnet18-stage4.pt", expected_sha256=sha256_file(OUT / "resnet18-stage4.pt"), device=device)
    evaluate(encoder, state)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "training_and_cached_evaluation_complete",
        "head_sha256": sha256_file(OUT / "dual-head.pt"), "backbone_sha256": sha256_file(OUT / "resnet18-stage4.pt"),
        "default_changed": False, "locked_test_opened": False})


if __name__ == "__main__":
    main()
