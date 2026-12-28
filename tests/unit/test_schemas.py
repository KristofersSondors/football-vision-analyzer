import pytest

from football_vision.common.schemas import BoundingBox, Detection


def test_bounding_box_dimensions_and_clipping() -> None:
    box = BoundingBox(-4, 5, 120, 80).clipped(frame_width=100, frame_height=60)
    assert box == BoundingBox(0, 5, 100, 60)
    assert box.width == 100
    assert box.height == 55


def test_invalid_bounding_box_is_rejected() -> None:
    with pytest.raises(ValueError):
        BoundingBox(10, 10, 10, 20)


def test_invalid_confidence_is_rejected() -> None:
    with pytest.raises(ValueError):
        Detection("d1", 0, 0.0, "player", 1.2, BoundingBox(0, 0, 10, 10))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_box_coordinates_are_rejected(value) -> None:
    with pytest.raises(ValueError, match="finite"):
        BoundingBox(value, 0, 10, 10)


def test_clipping_does_not_invent_edge_pixels_or_enlarge_subpixel_boxes() -> None:
    with pytest.raises(ValueError, match="intersect"):
        BoundingBox(110, 10, 115, 20).clipped(100, 100)
    assert BoundingBox(-1, 0, 0.25, 0.5).clipped(100, 100) == BoundingBox(0, 0, 0.25, 0.5)


def test_legacy_detection_defaults_to_filter_accepted() -> None:
    item = Detection("d", 0, 0, "player", 0.9, BoundingBox(0, 0, 10, 10)).to_dict()
    item.pop("field_filter_accepted")
    assert Detection.from_dict(item).field_filter_accepted


@pytest.mark.parametrize("value", [True, 1.5, 1.0, float("nan"), float("inf"), -1])
def test_detection_frame_index_is_a_real_nonnegative_integer(value):
    with pytest.raises(ValueError, match="frame index"):
        Detection("d", value, 0, "player", 0.9, BoundingBox(0, 0, 10, 10))


def test_detection_reader_rejects_truthy_string_flags_and_unknown_schema():
    item = Detection("d", 0, 0, "player", 0.9, BoundingBox(0, 0, 10, 10)).to_dict()
    with pytest.raises(ValueError, match="Boolean"):
        Detection.from_dict({**item, "field_filter_accepted": "false"})
    with pytest.raises(ValueError, match="schema version"):
        Detection.from_dict({**item, "schema_version": "future"})
