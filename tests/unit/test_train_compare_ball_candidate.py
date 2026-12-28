import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "train_compare_ball_candidate",
    Path(__file__).resolve().parents[2] / "scripts/train_compare_ball_candidate.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def report():
    return {
        "annotation_sha256": "same-data",
        "dataset": {"images": 140},
        "evaluation_protocol": {"iou_threshold": 0.5},
        "best_threshold": 0.74,
        "model": {"inference_resolution": 896, "nms_iou_threshold": 0.5},
        "split": "valid",
        "best": {"true_positives": 100, "false_positives": 5, "false_negatives": 37, "f1": 0.8},
    }


@pytest.mark.parametrize("fn,fp,passes", [(36, 5, True), (36, 6, False), (37, 4, False)])
def test_gate_requires_fewer_misses_without_more_false_positives(fn, fp, passes):
    baseline = report()
    candidate = copy.deepcopy(baseline)
    candidate["best"].update(false_negatives=fn, false_positives=fp)
    result = module.compare_reports(baseline, candidate)
    assert result["passes_fixed_threshold_gate"] is passes
    assert result["production_model_changed"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("annotation_sha256", "other-data"),
        ("split", "test"),
        ("best_threshold", 0.5),
        ("dataset", {"images": 141}),
        ("evaluation_protocol", {"iou_threshold": 0.1}),
        ("model", {"inference_resolution": 1024, "nms_iou_threshold": 0.5}),
    ],
)
def test_rejects_incompatible_comparisons(field, value):
    baseline = report()
    candidate = copy.deepcopy(baseline)
    candidate[field] = value
    with pytest.raises(ValueError, match="validation protocol"):
        module.compare_reports(baseline, candidate)


def test_recommendation_does_not_assume_baseline_is_v3():
    result = module.compare_reports(report(), report())
    assert "v3" not in result["recommendation"]
    assert "evaluated baseline" in result["recommendation"]
