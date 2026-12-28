from __future__ import annotations

import pytest

from scripts.stage_clean_partial_crops import crop_bounds


@pytest.mark.parametrize("size", [320, 640])
def test_crop_contains_reviewed_ball_with_noncentral_offset(size: int) -> None:
    box = [1000.0, 320.0, 12.0, 10.0]
    left, top = crop_bounds(box, 1920, 1080, size, key=17)
    assert 0 <= left <= 1920 - size
    assert 0 <= top <= 1080 - size
    assert left <= box[0] and box[0] + box[2] <= left + size
    assert top <= box[1] and box[1] + box[3] <= top + size
    assert (box[0] + box[2] / 2 - left, box[1] + box[3] / 2 - top) != (size / 2, size / 2)


def test_crop_rejects_box_outside_parent() -> None:
    with pytest.raises(ValueError, match="Invalid parent ball box"):
        crop_bounds([1900.0, 300.0, 30.0, 10.0], 1920, 1080, 320, key=1)
