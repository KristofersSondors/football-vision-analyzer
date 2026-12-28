from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

from football_vision.common.schemas import BoundingBox, Detection


def test_tracking_evaluation_matches_display_eligibility_without_new_confidence_filter():
    path = Path(__file__).resolve().parents[2] / "scripts/evaluate_tracking_job.py"
    spec = importlib.util.spec_from_file_location("evaluate_tracking_job", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ball = Detection("ball", 0, 0, "ball", 0.01, BoundingBox(0, 0, 5, 5), track_id=1000000)
    assert module._is_visible_ball(ball, "ball", show_untracked=False)
    assert not module._is_visible_ball(replace(ball, track_id=None), "ball", show_untracked=False)
    assert module._is_visible_ball(replace(ball, track_id=None), "ball", show_untracked=True)
    assert not module._is_visible_ball(
        replace(ball, field_filter_accepted=False), "ball", show_untracked=True
    )
    assert not module._is_visible_ball(
        replace(ball, participant_status="off_field"), "ball", show_untracked=True
    )
