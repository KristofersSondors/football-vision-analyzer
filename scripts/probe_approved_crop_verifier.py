"""Research-only crop-verifier probe with explicit, separate training provenance.

Frozen ImageNet ResNet18 features + balanced linear head. Fixed reject floor .05.
V1 uses existing admitted training data. Opt-in v2 adds 52 assistant-audited
2021 paint patches; 2022/2023 evaluation images never enter training. No defaults change.
"""

import json
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from stage_soccersum_evaluation import DEST, OUT, ROOT
from torch import nn
from torchvision.models import resnet18

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

TRAIN = ROOT / "data/processed/football-ball-post-infactory-focused-v1/train"
EXPERIMENT = ROOT / "outputs/training-experiments/approved-crop-verifier-v1"
WEIGHTS = ROOT / "models/pretrained/resnet18-f37072fd.pth"


def patch(px, box):
    x, y, w, h = box
    side = max(32, int(max(w, h) * 3))
    side = min(side, px.shape[0], px.shape[1])
    x0 = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
    y0 = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
    return cv2.resize(px[y0 : y0 + side, x0 : x0 + side], (96, 96))


def features(model, patches, device):
    result = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    with torch.inference_mode():
        for i in range(0, len(patches), 64):
            batch = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in patches[i : i + 64]])
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device).float() / 255
            result.append(model((tensor - mean) / std).cpu())
    return torch.cat(result).clone()


def train(model, device):
    coco = json.loads((TRAIN / "_annotations.coco.json").read_text())
    anns = defaultdict(list)
    for ann in coco["annotations"]:
        anns[ann["image_id"]].append(ann)
    patches, labels, provenance = [], [], []
    rng = random.Random(42)
    # Use all approved real-ball positives, without introducing external pseudo-labels.
    for im in coco["images"]:
        positives = anns[im["id"]]
        if not positives and max(im["width"], im["height"]) > 256:
            continue
        path = TRAIN / im["file_name"]
        px = cv2.imread(str(path))
        if positives:
            for ann in positives:
                patches.append(patch(px, ann["bbox"]))
                labels.append(1)
                provenance.append(
                    {
                        "image": im["file_name"],
                        "image_sha256": sha256_file(path),
                        "annotation_id": ann["id"],
                        "target": 1,
                    }
                )
        else:
            # Entire source crop was human-reviewed ball-absent. Every derived patch
            # stays negative; these are not unreviewed whole-frame missing labels.
            for aug in range(6):
                size = min(px.shape[:2])
                side = min(size, 40)
                if aug < 2:
                    x0, y0 = (px.shape[1] - side) // 2, (px.shape[0] - side) // 2
                else:
                    x0, y0 = (
                        rng.randrange(px.shape[1] - side + 1),
                        rng.randrange(px.shape[0] - side + 1),
                    )
                cropped = cv2.resize(px[y0 : y0 + side, x0 : x0 + side], (96, 96))
                if aug % 2:
                    cropped = cv2.flip(cropped, 1)
                patches.append(cropped)
                labels.append(0)
                provenance.append(
                    {
                        "image": im["file_name"],
                        "image_sha256": sha256_file(path),
                        "target": 0,
                        "augmentation": aug,
                    }
                )
    supplement = None
    if "--paint-supplement" in sys.argv:
        folder = OUT / "paint-training-proposals-2021"
        audit = json.loads((folder / "assistant-visual-audit.json").read_text())
        proposals = json.loads((folder / "proposals.json").read_text())["proposals"]
        accepted = set(audit["accepted_negative_proposal_ids"])
        for item in proposals:
            if item["proposal_id"] not in accepted:
                continue
            if not item["source_sequence"].startswith("2021-"):
                raise ValueError("Evaluation-year leakage")
            path = folder / f"paint-{item['proposal_id']:03}.png"
            if sha256_file(path) != item["patch_sha256"]:
                raise ValueError("Reviewed paint patch changed")
            px = cv2.imread(str(path))
            for aug in range(4):
                image = cv2.flip(px, 1) if aug % 2 else px
                image = np.clip(image.astype(float) * (0.9 if aug < 2 else 1.1), 0, 255).astype(
                    np.uint8
                )
                patches.append(image)
                labels.append(0)
                provenance.append(
                    {
                        "paint_proposal": item["proposal_id"],
                        "source_sequence": item["source_sequence"],
                        "patch_sha256": item["patch_sha256"],
                        "target": 0,
                        "augmentation": aug,
                    }
                )
        supplement = {
            "assistant_audit_sha256": sha256_file(folder / "assistant-visual-audit.json"),
            "proposals_sha256": sha256_file(folder / "proposals.json"),
            "training_year": "2021",
            "evaluation_years": ["2022", "2023"],
            "human_reviewed": False,
        }
    x = features(model, patches, device).to(device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.01)
    x = (x - mean) / std
    torch.manual_seed(42)
    head = nn.Linear(512, 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.1)
    weights = torch.where(y > 0, 1 / y.sum(), 1 / (1 - y).sum())
    for step in range(300):
        optimizer.zero_grad()
        loss = (
            nn.functional.binary_cross_entropy_with_logits(head(x).flatten(), y, reduction="none")
            * weights
        ).sum() / 2
        loss.backward()
        optimizer.step()
    state = {
        "weight": head.weight.detach().cpu(),
        "bias": head.bias.detach().cpu(),
        "mean": mean.cpu(),
        "std": std.cpu(),
    }
    torch.save(state, EXPERIMENT / "linear-head.pt")
    _write_json_atomic(
        EXPERIMENT / "training-provenance.json",
        {
            "source_annotations_sha256": sha256_file(TRAIN / "_annotations.coco.json"),
            "feature_weights_sha256": sha256_file(WEIGHTS),
            "positive_patches": sum(labels),
            "negative_patches": len(labels) - sum(labels),
            "derived_from_approved_train_only": supplement is None,
            "soccersum_training_used": supplement is not None,
            "research_paint_supplement": supplement,
            "reject_floor": 0.05,
            "entries": provenance,
        },
    )
    return state


def score(model, state, device, directory, coco, predictions):
    images = {im["id"]: im for im in coco["images"]}
    patches = []
    for p in predictions:
        im = images[p["image_id"]]
        patches.append(patch(cv2.imread(str(directory / im["file_name"])), p["bbox"]))
    x = features(model, patches, device)
    x = (x - state["mean"]) / state["std"]
    probabilities = torch.sigmoid(x @ state["weight"].T + state["bias"]).flatten().tolist()
    selected = []
    rejected = []
    for p, prob in zip(predictions, probabilities):
        item = dict(p, crop_verifier_ball_score=prob)
        (selected if prob >= 0.05 else rejected).append(item)
    return selected, rejected


def main():
    global EXPERIMENT
    if "--paint-supplement" in sys.argv:
        EXPERIMENT = EXPERIMENT.with_name("approved-crop-verifier-paint-v2")
    if sha256_file(WEIGHTS) != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
        raise ValueError("Pretrained weights hash mismatch")
    EXPERIMENT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = nn.Identity()
    model.eval().to(device)
    state = train(model, device)
    print("Approved-only verifier head trained", flush=True)
    datasets = [
        (
            "external243",
            ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid",
            ROOT / "outputs/training-experiments/ball-goal-v1/frozen-policy.predictions.json",
        ),
        ("soccersum750", DEST / "coco/valid", OUT / "candidate.predictions.json"),
    ]
    report = {
        "research_only": True,
        "production_changed": False,
        "threshold_predeclared": 0.05,
        "results": {},
    }
    for name, directory, predfile in datasets:
        coco = json.loads((directory / "_annotations.coco.json").read_text())
        predictions = json.loads(predfile.read_text())
        if name == "soccersum750" and "--paint-supplement" in sys.argv:
            coco["images"] = [
                im for im in coco["images"] if not im["source_sequence"].startswith("2021-")
            ]
            remaining = {im["id"] for im in coco["images"]}
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in remaining]
            predictions = [p for p in predictions if p["image_id"] in remaining]
            name = "soccersum2022-2023-evaluation500"
        selected, rejected = score(model, state, device, directory, coco, predictions)
        _write_json_atomic(EXPERIMENT / f"{name}.selected.json", selected)
        _write_json_atomic(EXPERIMENT / f"{name}.rejected.json", rejected)
        if name == "external243":
            before = evaluate_ball_predictions(coco, predictions, thresholds=[0.01])["best"]
            after = evaluate_ball_predictions(coco, selected, thresholds=[0.01])["best"]
            report["results"][name] = {"before": before, "after": after}
            print(
                name,
                "before/after TP FP",
                before["true_positives"],
                before["false_positives"],
                after["true_positives"],
                after["false_positives"],
                flush=True,
            )
        else:
            objects = json.loads((DEST / "all-objects.json").read_text())
            hazards = [dict(o, kind="penalty_mark") for o in objects if o["source_class_id"] == 5]
            report["results"][name] = {
                "before": summarize_published_box_matches(coco, predictions),
                "after": summarize_published_box_matches(coco, selected),
                "before_confusers": audit_ball_confusers(coco, predictions, hazards),
                "after_confusers": audit_ball_confusers(coco, selected, hazards),
            }
            print(
                name,
                "paint before/after",
                report["results"][name]["before_confusers"]["false_object_overlap_counts"],
                report["results"][name]["after_confusers"]["false_object_overlap_counts"],
                flush=True,
            )
    _write_json_atomic(EXPERIMENT / "report.json", report)


if __name__ == "__main__":
    main()
