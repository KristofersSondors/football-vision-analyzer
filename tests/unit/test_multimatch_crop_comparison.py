import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "crop_comparison",
    Path(__file__).resolve().parents[2] / "scripts/compare_multimatch_crop_fit.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def report():
    row = {
        "frame": 1,
        "image": "one.png",
        "pixel_file_sha256": "pixels",
        "target_xyxy": [1, 2, 3, 4],
    }
    return {
        "protocol": {"floor": 0.15},
        "config_sha256": "config",
        "boot_review_sha256": "review",
        "boot_reference_report_sha256": "report",
        "matches": {
            "match": {
                "labels_sha256": "labels",
                "rows": [row],
                "crops": 1,
                "matched_at_threshold": {"0.74": 1},
            }
        },
        "boot_locations": [row],
        "boot_hits_at_threshold": {"0.74": 0},
    }


def test_identical_diagnostics_have_zero_delta_and_never_deploy():
    result = module.compare(report(), report())
    assert result["matches"][0]["delta"] == {"0.74": 0}
    assert result["production_changed"] is False


@pytest.mark.parametrize("changed", ["protocol", "pixels", "labels", "boot"])
def test_changed_comparison_inputs_fail_closed(changed):
    old = report()
    new = copy.deepcopy(old)
    if changed == "protocol":
        new["protocol"]["floor"] = 0.2
    elif changed == "pixels":
        new["matches"]["match"]["rows"][0]["pixel_file_sha256"] = "different"
    elif changed == "labels":
        new["matches"]["match"]["labels_sha256"] = "different"
    else:
        new["boot_locations"][0]["target_xyxy"] = [2, 3, 4, 5]
    with pytest.raises(ValueError):
        module.compare(old, new)
