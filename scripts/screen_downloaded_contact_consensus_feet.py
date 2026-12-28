"""Same frozen40 foot/body targets under the separate three-observation route."""

from pathlib import Path

import cv2
import torch

from football_vision.common.config import load_config
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.native_consensus import three_observation_views
from football_vision.detection.native_contact import filter_native_view
from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
INFERRED = ROOT / "outputs/experiments/downloaded-contact-69-native-inference-20261027-v1"
OUT = ROOT / "outputs/experiments/downloaded-contact-69-consensus-feet40-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    provenance = read_json(INFERRED / "provenance.json")
    cases = read_json(INFERRED / "feet-model-cache.json")
    assert sha256_file(INFERRED / "feet-model-cache.json") == provenance["cache_sha256"]["feet-model-cache.json"]
    witness = read_json(ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2/status.json")
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    binding = load_config(config_path).corroborated_detail
    protected = {str(p): sha256_file(p) for p in (Path(__file__), INFERRED / "provenance.json",
        INFERRED / "feet-model-cache.json", config_path, ROOT / "src/football_vision/detection/native_consensus.py")}
    for case in cases:
        assert sha256_file(Path(case["path"])) == case["image_sha256"]
        protected[case["path"]] = case["image_sha256"]
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected,
        "same_frame_output_scales_score_floor": .74, "pair_iou": .5, "witness_floor": .5,
        "witness_iou": .5, "both_classifiers_each_actual_box_floor": .5,
        "size_field_temporal_gates_bypassed": True, "fake_motion_anchor_created": False,
        "output_checkpoint": provenance["checkpoint_sha256"], "witness_checkpoint": witness["final_checkpoint_sha256"],
        "training_admitted": False, "final_test_opened": False, "default_changed": False})
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    paint = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    flags = []
    for case in cases:
        frame = cv2.imread(case["path"])
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            view["trained_detail_witness"] = view["trained_detail"]
            for rows, a_key, b_key in ((view["proposals"], "old_scores", "partial_scores"),
                (view["trained_detail_witness"], "witness_old_scores", "witness_partial_scores")):
                boxes = [p["bbox"] for p in rows]
                view[a_key] = paint.score_boxes(frame, boxes)
                view[b_key] = partial.score_boxes(normalized, boxes)
            normal = []
            for p, a, b in zip(view["proposals"], view["old_scores"], view["partial_scores"], strict=True):
                normal.extend(filter_native_view([p], view["trained_detail_witness"], last_box=p["bbox"], old_scores=[a], partial_scores=[b]))
            view["filtered"] = normal
        extras = three_observation_views(case["views"], last_box=None, output_checkpoint=provenance["checkpoint_sha256"],
            witness_checkpoint=witness["final_checkpoint_sha256"])
        for view, extra in zip(case["views"], extras, strict=True):
            view["filtered"] += extra
        x, y, w, h = case["hazard"]
        survivors = [p for i, view in enumerate(case["views"]) for p in view["filtered"] if p["score"] >= .6
            and x <= p["bbox"][0] + p["bbox"][2] / 2 <= x + w and y <= p["bbox"][1] + p["bbox"][3] / 2 <= y + h
            and any(q["score"] >= .35 and box_iou(p["bbox"], q["bbox"]) >= .25 for q in case["views"][1 - i]["filtered"])]
        if survivors:
            flags.append({"case_id": case["case_id"], "survivors": survivors})
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "scored-cases.json", cases)
    _write_json_atomic(OUT / "report.json", {"cases": 40, "flagged_count": len(flags), "flagged_targets": flags,
        "limits": "Same reused publisher-derived foot/body controls, not new human labels or universal active-tracking safety proof."})
    print("three-observation foot/body flags", len(flags), "of40", flush=True)


if __name__ == "__main__":
    main()
