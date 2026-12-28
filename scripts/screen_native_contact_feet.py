"""Forty deterministic publisher-foot regions; research spatial stress screen.

Native windows are deliberately centered on confusers for evaluation only. No
motion/identity anchors are fabricated. Publisher ball labels are unreviewed;
audit images must be inspected and this set is never admitted into training.
"""

import gc
import math
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from check_native_contact_video import ROOT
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

OUT = ROOT / "outputs/experiments/contact-output-feet40-20261027-v1"
LABELS = ROOT / "data/external/soccersum-research-evaluation-v1/coco/valid/_annotations.coco.json"
OBJECTS = ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    coco = read_json(LABELS)
    images = {im["id"]: im for im in coco["images"] if not im["source_sequence"].startswith("2021-")}
    balls = defaultdict(list)
    for a in coco["annotations"]:
        balls[a["image_id"]].append(a["bbox"])
    pool = defaultdict(list)
    for person in read_json(OBJECTS):
        im = images.get(person["image_id"])
        if not im or person["source_class_id"] not in (0, 1, 2):
            continue
        x, y, w, h = person["bbox"]
        if w < 12 or h < 24:
            continue
        region = [x, y + .72 * h, w, .28 * h]
        cx, cy = x + w / 2, y + .88 * h
        if any(box_iou(region, b) > 0 or math.hypot(cx - (b[0] + b[2] / 2), cy - (b[1] + b[3] / 2))
            < 4 * max(b[2:]) + max(w, .28 * h) for b in balls[im["id"]]):
            continue
        path = LABELS.parent / im["file_name"]
        pool[im["source_sequence"]].append({"image_id": im["id"], "path": str(path),
            "image_sha256": im["image_sha256"], "source_sequence": im["source_sequence"],
            "hazard": region, "person_box": person["bbox"]})
    for group in pool.values():
        group.sort(key=lambda c: sha256(str((c["image_id"], c["hazard"])).encode()).hexdigest())
    cases, seen = [], set()
    while len(cases) < 40:
        old_count = len(cases)
        for source in sorted(pool):
            while pool[source] and pool[source][0]["image_id"] in seen:
                pool[source].pop(0)
            if pool[source] and len(cases) < 40:
                case = pool[source].pop(0)
                case["case_id"] = f"foot-{case['image_id']}"
                seen.add(case["image_id"])
                cases.append(case)
        if len(cases) == old_count:
            raise ValueError("Forty distinct eligible publisher-foot images unavailable")
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    binding = config.corroborated_detail
    trained = read_json(ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2/status.json")
    models = {"contact": (ROOT / binding.partial_contact_witness_path, binding.partial_contact_witness_sha256),
        "trained_detail": (Path(trained["final_checkpoint"]), trained["final_checkpoint_sha256"])}
    protected = {str(p): sha256_file(p) for p in (LABELS, OBJECTS, config_path, Path(__file__),
        ROOT / "src/football_vision/detection/native_contact.py")}
    for path, digest in list(models.values()) + [(ROOT / binding.head_path, binding.head_sha256),
        (ROOT / binding.partial_contact_head_path, binding.partial_contact_head_sha256),
        (ROOT / binding.backbone_path, binding.backbone_sha256)]:
        protected[str(path)] = digest
    for case in cases:
        protected[case["path"]] = case["image_sha256"]
        frame = cv2.imread(case["path"])
        assert frame is not None
        x, y, w, h = case["hazard"]
        case["views"] = []
        for size in (320, 640):
            cw, ch = min(size, frame.shape[1]), min(size, frame.shape[0])
            left = max(0, min(frame.shape[1] - cw, round(x + w / 2 - cw / 2)))
            top = max(0, min(frame.shape[0] - ch, round(y + h / 2 - ch / 2)))
            case["views"].append({"size": size, "origin": [left, top], "extent": [cw, ch]})
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected, "cases": cases,
        "output_floor": .6, "witness_floor": .5, "two_scale": True, "two_verifier_floor": .5,
        "score_target": "Candidate center inside publisher person bottom28pct; published ball neighborhoods excluded beforehand.",
        "training_admitted": False, "publisher_labels_unreviewed": True, "default_changed": False,
        "final_test_opened": False, "size_field_temporal_gates_bypassed": True, "fake_anchors_created": False})
    for stage, (checkpoint, _) in models.items():
        detector = RFDETRDetector(replace(config.ball_detector, checkpoint_path=str(checkpoint),
            inference_resolution=896, threshold=.35, class_thresholds={0: .35}, tiled_class_ids=[]))
        for i, case in enumerate(cases):
            frame = cv2.imread(case["path"])
            for view in case["views"]:
                left, top = view["origin"]
                cw, ch = view["extent"]
                view[stage] = rows(detector, frame[top:top + ch, left:left + cw], i, 0., left, top)
            if (i + 1) % 10 == 0:
                print(stage, i + 1, len(cases), flush=True)
        _write_json_atomic(OUT / f"{stage}-cache.json", cases)
        del detector
        gc.collect()
        torch.cuda.empty_cache()
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    paint = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    flags, tiles = [], []
    for case in cases:
        frame = cv2.imread(case["path"])
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            proposals = view["contact"]
            a = paint.score_boxes(frame, [p["bbox"] for p in proposals])
            b = partial.score_boxes(normalized, [p["bbox"] for p in proposals])
            passed = []
            for p, old, context in zip(proposals, a, b, strict=True):
                passed.extend(filter_native_view([p], view["trained_detail"], last_box=p["bbox"],
                    old_scores=[old], partial_scores=[context]))
            view.update(paint_scores=a, partial_scores=b, filtered=passed)
        x, y, w, h = case["hazard"]
        survivors = [p for i, view in enumerate(case["views"]) for p in view["filtered"] if p["score"] >= .6
            and x <= p["bbox"][0] + p["bbox"][2] / 2 <= x + w and y <= p["bbox"][1] + p["bbox"][3] / 2 <= y + h
            and any(q["score"] >= .35 and box_iou(p["bbox"], q["bbox"]) >= .25 for q in case["views"][1 - i]["filtered"])]
        if survivors:
            flags.append({"case_id": case["case_id"], "survivors": survivors})
        size = 128
        left = max(0, min(frame.shape[1] - size, round(x + w / 2 - size / 2)))
        top = max(0, min(frame.shape[0] - size, round(y + h / 2 - size / 2)))
        crop = frame[top:top + size, left:left + size].copy()
        cv2.rectangle(crop, (round(x - left), round(y - top)), (round(x + w - left), round(y + h - top)), (255, 0, 255), 1)
        tile = np.full((292, 256, 3), 20, np.uint8)
        tile[30:286] = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, case["case_id"], (5, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        tiles.append(tile)
    for page in range(5):
        eight = tiles[page * 8:(page + 1) * 8]
        cv2.imwrite(str(OUT / f"foot-audit-{page + 1}.png"), np.vstack([np.hstack(eight[:4]), np.hstack(eight[4:])]))
    _write_json_atomic(OUT / "scored-cases.json", cases)
    _write_json_atomic(OUT / "report.json", {"cases": len(cases), "flagged_foot_regions": flags,
        "flagged_count": len(flags), "source_sequences": sorted({c["source_sequence"] for c in cases}),
        "limits": "Spatial confuser screen only. Publisher person/ball labels unreviewed; inspect every target. No training admission, fake motion anchors, final-test access or universal no-boot-error claim."})
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    print("flagged foot regions", len(flags), "of", len(cases), flush=True)


if __name__ == "__main__":
    main()
