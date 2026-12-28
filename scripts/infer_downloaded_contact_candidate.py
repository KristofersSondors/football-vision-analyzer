"""Fresh final-epoch boxes in frozen video and confuser windows; no GT search."""

import gc
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from check_native_contact_confusers import frame_for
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

OUT = ROOT / "outputs/experiments/downloaded-contact-69-native-inference-20261027-v1"
TRAINED = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"
WITNESS = ROOT / "outputs/experiments/trained-native-context-epoch-aware-20261027-v2"
FEET = ROOT / "outputs/experiments/contact-output-feet40-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    status = read_json(TRAINED / "status.json")
    assert status["status"] == "completed"
    checkpoint = Path(status["final_checkpoint"])
    assert sha256_file(checkpoint) == status["final_checkpoint_sha256"]
    requests = read_json(WITNESS / "native-model-cache.json")
    negatives = read_json(WITNESS / "negative-model-cache.json")
    feet = read_json(FEET / "scored-cases.json")
    seal = read_json(ROOT / "outputs/experiments/native-context-ranking-evidence-20261027.json")
    for path in (WITNESS / "native-model-cache.json", WITNESS / "negative-model-cache.json", FEET / "scored-cases.json"):
        assert sha256_file(path) == seal["artifacts_sha256"][str(path.relative_to(ROOT))]
    config_file = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_file)
    binding = config.corroborated_detail
    inputs = [checkpoint, SOURCE, config_file, Path(__file__), TRAINED / "status.json",
        WITNESS / "native-model-cache.json", WITNESS / "negative-model-cache.json", FEET / "scored-cases.json"]
    protected = {str(p): sha256_file(p) for p in inputs}
    for case in negatives + feet:
        assert sha256_file(Path(case["path"])) == case["image_sha256"]
        protected[case["path"]] = case["image_sha256"]
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected,
        "model_checkpoint_sha256": status["final_checkpoint_sha256"], "threshold": .35,
        "native_windows": [320, 640], "truth_used_for_search": False,
        "search_anchors": "Unchanged original506 observed anchors only; all search centers predate new training.",
        "foot_cases": 40, "penalty_leg_cases": 21, "default_changed": False, "final_test_opened": False})
    detector = RFDETRDetector(replace(config.ball_detector, checkpoint_path=str(checkpoint), threshold=.35,
        class_thresholds={0: .35}, inference_resolution=896, tiled_class_ids=[]))
    cap = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for plans in requests.values():
                request = plans.get(str(index))
                if request:
                    for view in request["views"]:
                        left, top = view["origin"]
                        w, h = view["extent"]
                        view["proposals"] = rows(detector, frame[top:top + h, left:left + w], index, index / 25, left, top)
            index += 1
            if index % 100 == 0:
                print("fresh native video frames", index, flush=True)
    finally:
        cap.release()
    assert index == 700
    _write_json_atomic(OUT / "native-model-cache.json", requests)
    for kind, cases in (("negative", negatives), ("feet", feet)):
        for i, case in enumerate(cases):
            frame = frame_for(case) if kind == "negative" else cv2.imread(case["path"])
            assert frame is not None
            for view in case["views"]:
                left, top = view["origin"]
                w, h = view["extent"]
                view["proposals"] = rows(detector, frame[top:top + h, left:left + w], i, 0., left, top)
            if (i + 1) % 10 == 0:
                print(kind, i + 1, len(cases), flush=True)
        _write_json_atomic(OUT / f"{kind}-model-cache.json", cases)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    paint = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    flagged = []
    for case in feet:
        frame = cv2.imread(case["path"])
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            proposed = view["proposals"]
            a = paint.score_boxes(frame, [p["bbox"] for p in proposed])
            b = partial.score_boxes(normalized, [p["bbox"] for p in proposed])
            passed = []
            for p, av, bv in zip(proposed, a, b, strict=True):
                passed.extend(filter_native_view([p], view["trained_detail"], last_box=p["bbox"],
                    old_scores=[av], partial_scores=[bv]))
            view.update(new_paint_scores=a, new_partial_scores=b, new_filtered=passed)
        x, y, w, h = case["hazard"]
        survivors = [p for i, v in enumerate(case["views"]) for p in v["new_filtered"] if p["score"] >= .6
            and x <= p["bbox"][0] + p["bbox"][2] / 2 <= x + w and y <= p["bbox"][1] + p["bbox"][3] / 2 <= y + h
            and any(q["score"] >= .35 and box_iou(p["bbox"], q["bbox"]) >= .25 for q in case["views"][1 - i]["new_filtered"])]
        if survivors:
            flagged.append({"case_id": case["case_id"], "survivors": survivors})
    _write_json_atomic(OUT / "feet-scored-cache.json", feet)
    _write_json_atomic(OUT / "feet-report.json", {"cases": 40, "flagged_count": len(flagged), "flagged_targets": flagged,
        "limits": "Same frozen publisher-derived foot/body regions, fixed trained-detail corroborator, fresh candidate boxes and classifier scores. Spatial-only stress screen, not active-track safety proof or new human truth."})
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "provenance.json", {"status": "completed", "protected_inputs": protected,
        "checkpoint_sha256": status["final_checkpoint_sha256"],
        "cache_sha256": {name: sha256_file(OUT / name) for name in ("native-model-cache.json", "negative-model-cache.json", "feet-model-cache.json")},
        "fresh_detector_inference": True, "default_changed": False, "final_test_opened": False})
    print("foot/body target flags", len(flagged), "of40", flush=True)


if __name__ == "__main__":
    main()
