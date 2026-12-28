from scripts.prepare_ball_crop_experiment import _crop_origin


def test_crop_origin_contains_fractional_ball_box() -> None:
    box = [601.3, 300.4, 7.7, 8.2]
    x, y = _crop_origin(1920, 1080, 540, box, "sample")
    assert 0 <= x <= 1920 - 540
    assert 0 <= y <= 1080 - 540
    assert x <= box[0] and box[0] + box[2] <= x + 540
    assert y <= box[1] and box[1] + box[3] <= y + 540


def test_crop_origin_at_edges() -> None:
    for box in ([0.3, 0.4, 8.5, 8.6], [1908.3, 1068.3, 11.2, 11.2]):
        x, y = _crop_origin(1920, 1080, 540, box, str(box))
        assert 0 <= x <= 1920 - 540
        assert 0 <= y <= 1080 - 540
        assert x <= box[0] and box[0] + box[2] <= x + 540
        assert y <= box[1] and box[1] + box[3] <= y + 540
