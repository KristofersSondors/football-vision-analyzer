from football_vision.evaluation.camera_scale_validation import (
    camera_scale_counts,
    camera_validation_guards,
)


def test_source_not_tiny_player_can_be_tiny_at_network_input():
    counts = camera_scale_counts(
        [[10, 10, 30, 55]], [[10, 10, 30, 55, 0.8]], threshold=0.35, width=3840, height=1906
    )
    assert counts["tiny_total"] == 0
    assert counts["input_tiny_total"] == counts["input_tiny_matched"] == 1


def test_two_validation_sets_cannot_trade_away_old_precision_or_ordinary_players():
    old = {
        "valid": {"TP": 1000, "precision": 0.98},
        "aligned_valid": {
            "FN": 100,
            "precision": 0.95,
            "tiny_matched": 30,
            "overlap_matched": 40,
            "input_tiny_matched": 50,
        },
    }
    good = {
        "valid": {"TP": 995, "precision": 0.978},
        "aligned_valid": {
            "FN": 89,
            "precision": 0.95,
            "tiny_matched": 31,
            "overlap_matched": 41,
            "input_tiny_matched": 51,
        },
    }
    assert all(camera_validation_guards(good, old).values())
    worse = {**good, "valid": {"TP": 989, "precision": 0.97}}
    gates = camera_validation_guards(worse, old)
    assert not gates["ordinary_coverage_at_least_99pct"]
    assert not gates["ordinary_precision_within_half_point"]
