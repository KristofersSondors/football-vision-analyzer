"""Adversarial spatial-only native-window boot/penalty-mark regression screen.

Negative locations deliberately choose the windows for EVALUATION only. No
track, motion anchor or active-ball identity is synthesized. Size, field and
temporal gates are bypassed: this stresses the image-evidence gates alone.
Publisher penalty labels are unreviewed, so inspect the resulting contact sheets.
"""

import gc
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from check_native_contact_video import ROOT, SOURCE
from run_motion_detail_replay import rows

from football_vision.common.config import load_config
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.native_contact import filter_native_view
from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT / "outputs/experiments/native-contact-confusers-20261027-v1"
LABELS = ROOT / "data/external/soccersum-research-evaluation-v1/coco/valid/_annotations.coco.json"
OBJECTS = ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json"


def frame_for(case):
    if case["kind"] == "penalty_mark":
        return cv2.imread(case["path"])
    cap = cv2.VideoCapture(str(SOURCE))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 231)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Cannot read known leg-confusion source")
    return frame


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    binding = config.corroborated_detail
    coco = read_json(LABELS)
    images = {im["id"]: im for im in coco["images"] if not im["source_sequence"].startswith("2021-")}
    balls = {}
    for a in coco["annotations"]:
        balls.setdefault(a["image_id"], []).append(a["bbox"])
    hazards = [o for o in read_json(OBJECTS) if o["source_class_id"] == 5 and o["image_id"] in images
        and not any(box_iou(o["bbox"], b) >= .1 for b in balls.get(o["image_id"], []))]
    prior = read_json(ROOT / "outputs/experiments/partial-normalization-20261026-v1/report.json")
    old_errors = {p["image_id"] for p in prior["results"]["paint500"]["baseline"]["confusers"]["false_detections"]
        if "penalty_mark" in p["overlaps"]}
    hazards.sort(key=lambda o: (o["image_id"] not in old_errors,
        sha256(str((images[o["image_id"]]["file_name"], o["bbox"])).encode()).hexdigest()))
    cases, seen = [], set()
    for hazard in hazards:
        im = images[hazard["image_id"]]
        if im["id"] in seen:
            continue
        path = LABELS.parent / im["file_name"]
        if sha256_file(path) != im["image_sha256"]:
            raise ValueError("Publisher source image changed")
        seen.add(im["id"])
        cases.append({"case_id": f"paint-{im['id']}", "image_id": im["id"], "kind": "penalty_mark",
            "path": str(path), "source_sequence": im["source_sequence"], "hazard": hazard["bbox"],
            "image_sha256": im["image_sha256"], "prior_known_penalty_error": im["id"] in old_errors})
        if len(cases) == 20:
            break
    if len(cases) != 20 or not old_errors.issubset(seen):
        raise ValueError("Requested twenty cases including both inherited paint errors unavailable")
    cases.append({"case_id": "known-leg-frame231", "kind": "boot_leg", "path": str(SOURCE),
        "hazard": [975., 779.5, 45., 57.], "source_frame_index": 231, "image_sha256": sha256_file(SOURCE)})
    protected = {str(p): sha256_file(p) for p in (LABELS, OBJECTS, SOURCE, config_path, Path(__file__),
        ROOT / "src/football_vision/detection/native_contact.py")}
    for path, digest in ((binding.detail_checkpoint_path, binding.detail_checkpoint_sha256),
        (binding.partial_contact_witness_path, binding.partial_contact_witness_sha256),
        (binding.head_path, binding.head_sha256), (binding.partial_contact_head_path, binding.partial_contact_head_sha256),
        (binding.backbone_path, binding.backbone_sha256)):
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Frozen model changed")
        protected[str(ROOT / path)] = digest
    for case in cases:
        protected[case["path"]] = case["image_sha256"]
        frame = frame_for(case)
        if frame is None:
            raise ValueError("Missing source image")
        x, y, w, h = case["hazard"]
        case["views"] = []
        for size in (320, 640):
            width, height = min(size, frame.shape[1]), min(size, frame.shape[0])
            left = max(0, min(frame.shape[1] - width, round(x + w / 2 - width / 2)))
            top = max(0, min(frame.shape[0] - height, round(y + h / 2 - height / 2)))
            case["views"].append({"size": size, "origin": [left, top], "extent": [width, height]})
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected, "cases": cases,
        "training_started": False, "production_changed": False, "final_test_opened": False,
        "screen": "Spatial-only two-checkpoint two-scale two-classifier stress test. Known negative locations choose windows; no temporal/field/size guard or fabricated active track. Evaluation only; no accuracy-generalization claim."})
    detector_config = replace(config.ball_detector, inference_resolution=896, threshold=.05,
        class_thresholds={0: .05}, tiled_class_ids=[])
    for stage, checkpoint, key in (("detail", binding.detail_checkpoint_path, "proposals"),
        ("contact_witness", binding.partial_contact_witness_path, "support")):
        detector = RFDETRDetector(replace(detector_config, checkpoint_path=checkpoint))
        for index, case in enumerate(cases):
            frame = frame_for(case)
            for view in case["views"]:
                left, top = view["origin"]
                width, height = view["extent"]
                predictions = rows(detector, frame[top:top + height, left:left + width], index, 0., left, top)
                view[key] = [p for p in predictions if p["score"] >= (.35 if stage == "detail" else .5)]
            print(stage, index + 1, len(cases), flush=True)
        _write_json_atomic(OUT / f"{stage}-cache.json", cases)
        del detector
        gc.collect()
        torch.cuda.empty_cache()
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    old = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    tiles, false_cases = [], []
    for case in cases:
        frame = frame_for(case)
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            proposals = view["proposals"]
            a = old.score_boxes(frame, [p["bbox"] for p in proposals])
            b = partial.score_boxes(normalized, [p["bbox"] for p in proposals])
            passed = []
            for p, old_score, partial_score in zip(proposals, a, b, strict=True):
                # Deliberately bypass last-ball size evidence in this stress
                # screen: do NOT invent a motion anchor on a known negative.
                passed.extend(filter_native_view([p], view["support"], last_box=p["bbox"],
                    old_scores=[old_score], partial_scores=[partial_score]))
            view.update(old_scores=a, partial_scores=b, image_gate_passed=passed)
        survivors = [p for i, v in enumerate(case["views"]) for p in v["image_gate_passed"]
            if p["score"] >= .6 and box_iou(p["bbox"], case["hazard"]) >= .1
            and any(q["score"] >= .35 and box_iou(p["bbox"], q["bbox"]) >= .25
                for q in case["views"][1 - i]["image_gate_passed"])]
        if survivors:
            false_cases.append({"case_id": case["case_id"], "kind": case["kind"], "survivors": survivors})
        x, y, w, h = case["hazard"]
        tile = np.full((250, 320, 3), 20, np.uint8)
        left = max(0, min(frame.shape[1] - 96, round(x + w / 2 - 48)))
        top = max(0, min(frame.shape[0] - 96, round(y + h / 2 - 48)))
        crop = frame[top:top + 96, left:left + 96].copy()
        cv2.rectangle(crop, (round(x - left), round(y - top)), (round(x + w - left), round(y + h - top)), (255, 0, 255), 1)
        tile[40:232, 64:256] = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, case["case_id"], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        tiles.append(tile)
    for page in range((len(tiles) + 11) // 12):
        selected = tiles[page * 12:(page + 1) * 12]
        selected += [np.zeros_like(tiles[0]) for _ in range(12 - len(selected))]
        cv2.imwrite(str(OUT / f"negative-audit-{page + 1}.png"), np.vstack([np.hstack(selected[i:i + 4]) for i in (0, 4, 8)]))
    _write_json_atomic(OUT / "scored-cases.json", cases)
    _write_json_atomic(OUT / "report.json", {"case_count": len(cases), "penalty_cases": 20, "known_boot_leg_cases": 1,
        "native_views": len(cases) * 2, "spatial_false_acceptance_cases": len(false_cases), "false_cases": false_cases,
        "inherited_paint_error_image_ids": sorted(old_errors),
        "limits": "Negative-target spatial stress screen, not active tracking or independent ball recall. Publisher labels not human reviewed. Case locations choose diagnostic windows only; no training, fake motion anchors or held-out-test access."})
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    print("spatial false acceptance cases", len(false_cases), "of", len(cases), flush=True)


if __name__ == "__main__":
    main()
