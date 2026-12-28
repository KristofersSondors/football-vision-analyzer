from dataclasses import replace

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.player_box_refinement import refine_player_boxes


def row(identity="base", confidence=0.4, box=None):
    return Detection(identity, 0, 0, "player", confidence, box or BoundingBox(100, 100, 120, 140))


def test_refinement_selects_real_two_view_observation_without_adding_people():
    anchor = row()
    a = row("f00000000-native00-p", 0.9, BoundingBox(101, 101, 121, 141))
    b = row("f00000000-native01-p", 0.8, BoundingBox(102, 101, 122, 141))
    assert refine_player_boxes([anchor], [a]) == [anchor]
    assert refine_player_boxes([anchor], [a, b]) == [a]
    assert refine_player_boxes([], [a, b]) == []


def test_low_quality_off_field_or_ambiguous_replacement_abstains():
    anchor = row(confidence=0.95)
    a, b = row("f00000000-native00-p", 0.9), row("f00000000-native01-p", 0.8)
    assert refine_player_boxes([anchor], [a, b]) == [anchor]
    assert refine_player_boxes([row()], [a, replace(b, field_filter_accepted=False)]) == [row()]
    second = row("second", box=BoundingBox(101, 100, 121, 140))
    assert refine_player_boxes([row(), second], [a, b]) == [row(), second]
