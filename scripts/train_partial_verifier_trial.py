"""Two predeclared, training-only verifier trials; fixed-threshold development checks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.partial_ball_verifier import (
    PartialBallFeatures,
    crop_pair,
    score_partial_features,
)
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.partial_verifier import fit_partial_head, partial_sample_weights
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1"
DATA = ROOT / "data/processed/football-ball-balanced-100-crops-v1"
BACKBONE = ROOT / "models/pretrained/resnet18-f37072fd.pth"
BACKBONE_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
OLD_HEAD = ROOT / "models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt"
OLD_HEAD_SHA = "7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54"
MASSES = {"partial": .30, "ordinary": .20, "kit_boot": .35, "paint": .15}


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["image_id"]].append(row)
    return result


def make_training_pairs():
    labels = DATA / "train/_annotations.coco.json"
    plan_path = ROOT / "data/annotations/balanced-hard-100-approved-v1/sampling-balanced_crop.json"
    plan = read_json(plan_path)
    if sha256_file(labels) != plan["annotations_sha256"]:
        raise ValueError("Reviewed labels changed")
    coco = read_json(labels)
    parents = {row["image_id"]: row for row in plan["records"]}
    anns = grouped(coco["annotations"])
    partial_parents = {parents[im["id"]]["parent_key"] for im in coco["images"]
                       if im["ball_visibility"] == "visible_partial" and anns[im["id"]]}
    pairs, rows = [], []

    def add(frame, box, row, flip=False, brightness=1.):
        pair = crop_pair(frame, box)
        if flip:
            pair = np.stack([cv2.flip(p, 1) for p in pair])
        if brightness != 1.:
            pair = np.clip(pair.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        pairs.append(pair)
        rows.append(dict(row, flip=flip, brightness=brightness))

    for im in coco["images"]:
        positive = anns[im["id"]]
        if not positive and max(im["width"], im["height"]) > 256:
            continue  # No pseudo-negatives from incomplete full-frame annotations.
        path = DATA / "train" / im["file_name"]
        frame = cv2.imread(str(path))
        record = parents[im["id"]]
        base = {"image_id": im["id"], "file_name": im["file_name"], "image_sha256": sha256_file(path),
                "parent": record["parent_key"], "source": record["source"]}
        if positive:
            group = "partial" if record["parent_key"] in partial_parents else "ordinary"
            for annotation in positive:
                row = dict(base, target=1, group=group, annotation_id=annotation["id"])
                for flip in (False, True):
                    add(frame, annotation["bbox"], row, flip=flip)
        else:
            # These exact small crops were previously admitted as ball-absent.
            # Dense native windows capture boots/kit instead of mostly grass.
            for size in (32, 64, 96):
                size = min(size, *frame.shape[:2])
                for cy in np.linspace(size / 2, frame.shape[0] - size / 2, 3):
                    for cx in np.linspace(size / 2, frame.shape[1] - size / 2, 3):
                        box = [float(cx - size / 6), float(cy - size / 6), size / 3, size / 3]
                        add(frame, box, dict(base, target=0, group="kit_boot", negative_window=box))
    folder = ROOT / "outputs/soccersum-external-audit-v1/paint-training-proposals-2021"
    audit = read_json(folder / "assistant-visual-audit.json")
    accepted = set(audit["accepted_negative_proposal_ids"])
    for item in read_json(folder / "proposals.json")["proposals"]:
        if item["proposal_id"] not in accepted:
            continue
        if not item["source_sequence"].startswith("2021-"):
            raise ValueError("Evaluation-year leakage")
        path = folder / f"paint-{item['proposal_id']:03}.png"
        if sha256_file(path) != item["patch_sha256"]:
            raise ValueError("Inherited paint crop changed")
        frame = cv2.resize(cv2.imread(str(path)), (96, 96))
        for flip, brightness in ((False, .9), (True, .9), (False, 1.1), (True, 1.1)):
            add(frame, [32, 32, 32, 32], {"target": 0, "group": "paint",
                "parent": item["patch_sha256"], "source": item["source_sequence"],
                "proposal_id": item["proposal_id"], "assistant_audited_not_human_approved": True},
                flip=flip, brightness=brightness)
    protected = {str(path): sha256_file(path) for path in (labels, plan_path,
                 folder / "assistant-visual-audit.json", folder / "proposals.json")}
    _write_json_atomic(OUT / "training-provenance.json", {
        "source_inputs": protected, "groups": dict(Counter(row["group"] for row in rows)),
        "entries": rows, "group_masses": MASSES, "parent_balanced": True,
        "training_labels_modified": False, "validation_training_used": False,
        "locked_test_opened": False, "rights": "Noncommercial research only; inherited assistant paint supplement is not human ground truth."})
    return pairs, rows


def score_rows(encoder, heads, directory, coco, proposals):
    images = {im["id"]: im for im in coco["images"]}
    grouped_proposals = grouped(proposals)
    scores = {name: [] for name in heads}
    for iid, props in grouped_proposals.items():
        frame = cv2.imread(str(directory / images[iid]["file_name"]))
        x = encoder.encode([crop_pair(frame, p["bbox"]) for p in props])
        for name, state in heads.items():
            scores[name].extend(dict(p, partial_verifier_score=s)
                for p, s in zip(props, score_partial_features(state, x), strict=True))
    return scores


def evaluate(encoder):
    if sha256_file(OLD_HEAD) != OLD_HEAD_SHA:
        raise ValueError("Baseline head changed")
    heads = {"old_guard": torch.load(OLD_HEAD, map_location="cpu", weights_only=True)}
    heads.update({arm: torch.load(OUT / f"{arm}.pt", map_location="cpu", weights_only=True)
                  for arm in ("context_balanced", "dual_balanced")})
    results = {}
    runtime = ROOT / "outputs/experiments/precision-detail-runtime-20261026-v2"
    for name in ("chelsea140", "external243"):
        baseline_report = read_json(runtime / name / "report.json")
        specialist_report = read_json(ROOT / f"outputs/training-experiments/contact-focus-20261026-v1/epoch-2/{name}/report.json")
        if specialist_report["annotation_sha256"] != baseline_report["annotation_sha256"]:
            raise ValueError("Evaluation split changed")
        for report in (baseline_report, specialist_report):
            for key in ("annotation", "prediction"):
                if sha256_file(Path(report[f"{key}_file"])) != report[f"{key}_sha256"]:
                    raise ValueError("Evaluation cache changed")
        labels = Path(baseline_report["annotation_file"])
        coco = read_json(labels)
        primary = read_json(Path(baseline_report["prediction_file"]))
        occupied = {p["image_id"] for p in primary}
        props = [p for p in read_json(Path(specialist_report["prediction_file"]))
                 if p["score"] >= .5 and p["image_id"] not in occupied]
        scored = score_rows(encoder, heads, labels.parent, coco, props)
        results[name] = {"baseline": baseline_report["best"], "arms": {}}
        for arm, rows in scored.items():
            selected = list(primary)
            for proposals in grouped(rows).values():
                eligible = [p for p in proposals if p["partial_verifier_score"] >= .5]
                if eligible:
                    best = max(eligible, key=lambda p: p["score"])
                    if all(box_iou(best["bbox"], p["bbox"]) >= .25 for p in eligible):
                        selected.append(dict(best, contact_specialist=True))
            _write_json_atomic(OUT / f"{arm}-{name}-scored.json", rows)
            _write_json_atomic(OUT / f"{arm}-{name}-selected.json", selected)
            metrics = evaluate_ball_predictions(coco, selected, thresholds=[.5])["best"]
            results[name]["arms"][arm] = metrics
            print(name, arm, {k: metrics[k] for k in ("true_positives", "false_positives", "false_negatives")},
                  "partial", metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"], flush=True)
        # Ground-truth crop scores are diagnostics only, never selection proposals.
        truth_scores = score_rows(encoder, heads, labels.parent, coco,
            [dict(a, score=1.) for a in coco["annotations"]])
        _write_json_atomic(OUT / f"{name}-gt-crop-diagnostic-not-detections.json", truth_scores)
    directory = ROOT / "data/external/soccersum-research-evaluation-v1/coco/valid"
    coco = read_json(directory / "_annotations.coco.json")
    coco["images"] = [im for im in coco["images"] if not im["source_sequence"].startswith("2021-")]
    image_ids = {im["id"] for im in coco["images"]}
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in image_ids]
    proposals = read_json(ROOT / "outputs/training-experiments/approved-crop-verifier-paint-v2/soccersum2022-2023-evaluation500.runtime-scored.json")
    proposals = [p for p in proposals if p["image_id"] in image_ids]
    scored = score_rows(encoder, heads, directory, coco, proposals)
    objects = read_json(ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json")
    hazards = [dict(o, kind="penalty_mark") for o in objects if o["source_class_id"] == 5]
    results["paint500_cached_proposal_screen"] = {}
    for arm, rows in scored.items():
        selected = [p for p in rows if p["partial_verifier_score"] >= .5]
        results["paint500_cached_proposal_screen"][arm] = {
            "matches": summarize_published_box_matches(coco, selected),
            "confusers": audit_ball_confusers(coco, selected, hazards)}
        _write_json_atomic(OUT / f"{arm}-paint500-scored.json", rows)
        print("paint500", arm, results["paint500_cached_proposal_screen"][arm]["confusers"]["false_object_overlap_counts"], flush=True)
    _write_json_atomic(OUT / "evaluation.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.evaluate_only:
        OUT.mkdir(parents=True, exist_ok=False)
        _write_json_atomic(OUT / "policy.json", {
            "arms": ["context_balanced", "dual_balanced"], "features": "Frozen ResNet18, 96px context3x plus optional tight1.25x",
            "group_masses": MASSES, "optimization": "300 full-batch AdamW steps, lr .01, weight_decay .1, seed42; weighted feature normalization",
            "selection": "Keep previous precision+detail outputs unchanged. Only empty frames: epoch2 contact observation >=.50 AND verifier>=.50; distinct supported objects abstain at IoU.25.",
            "promotion_gate": "Chelsea partialTP>1 totalTP>=114 FP=0; external TP>=125 FP<=7; no increase in penalty-mark overlaps on the fixed 500-image cached proposal screen. Further fresh inference and video required before a runtime claim.",
            "limitations": "Reused development sets. Parent/source-balanced derived views are not new independent data. Paint2021 inherited assistant supplement is not human-approved. Locked test untouched; no default changes."})
        _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "verify_frozen_training_data"})
        integrity = verify_frozen_dataset(DATA, registry_path=ROOT / "data/annotations/balanced-hard-100-approved-v1/crop-training-splits.json",
            project_root=ROOT, task="ball")
        _write_json_atomic(OUT / "data-integrity.json", integrity)
    encoder = PartialBallFeatures(BACKBONE, expected_sha256=BACKBONE_SHA, device=args.device)
    if not args.evaluate_only:
        pairs, records = make_training_pairs()
        print("Training views", len(records), dict(Counter(row["group"] for row in records)), flush=True)
        _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "encode_train_only_native_crops", "views": len(records)})
        features = encoder.encode(pairs)
        del pairs
        targets = torch.tensor([row["target"] for row in records], dtype=torch.float32)
        weights = partial_sample_weights(records, MASSES)
        torch.save({"features": features, "targets": targets, "weights": weights}, OUT / "train-features.pt")
        losses = {}
        for arm, x in (("context_balanced", features[:, 512:]), ("dual_balanced", features)):
            state, log = fit_partial_head(x, targets, weights)
            torch.save(state, OUT / f"{arm}.pt")
            losses[arm] = log
            print("Trained", arm, log[-1], flush=True)
        _write_json_atomic(OUT / "training-loss.json", losses)
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fixed_threshold_development_and_paint_checks"})
    evaluate(encoder)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "training_and_cached_development_evaluation_complete",
        "default_changed": False, "locked_test_opened": False, "training_labels_modified": False})


if __name__ == "__main__":
    main()
