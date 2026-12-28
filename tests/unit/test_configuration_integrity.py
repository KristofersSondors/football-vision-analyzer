import json

import pytest

from football_vision.training.configuration_integrity import (
    canonical_json_configuration,
    json_configuration_matches,
)


def test_class_maps_and_thresholds_survive_json_roundtrip():
    actual = {
        "detector": {"class_map": {1: "player"}, "class_thresholds": {1: 0.35}},
        "tiles": [0, 1],
    }
    saved = json.loads(json.dumps(actual))
    assert actual != saved
    assert json_configuration_matches(actual, saved)


@pytest.mark.parametrize(
    "saved",
    [
        {"threshold": 0.15, "tiles": [0, 1], "enabled": True},
        {"threshold": 0.35, "tiles": [1, 0], "enabled": True},
        {"threshold": 0.35, "tiles": [0, 1], "enabled": 1},
        {"threshold": ".35", "tiles": [0, 1], "enabled": True},
    ],
)
def test_real_configuration_changes_still_fail(saved):
    assert not json_configuration_matches(
        {"threshold": 0.35, "tiles": [0, 1], "enabled": True}, saved
    )


def test_mixed_integer_text_keys_must_not_silently_collapse():
    with pytest.raises(ValueError, match="colliding"):
        canonical_json_configuration({1: "player", "1": "different"})


def test_nonfinite_configuration_is_rejected():
    with pytest.raises(ValueError):
        canonical_json_configuration({"threshold": float("nan")})
