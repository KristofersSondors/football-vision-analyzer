import numpy as np

from football_vision.tracking.broadcast import boundary, projected, select, tile_fragments


def test_missing_pitch_fails_open():
    assert boundary(np.zeros((100, 200, 3), np.uint8)) is None
    x = np.array([[0, 10, 20, 20, 40, 0.9, 1]])
    assert select(x, np.array([[np.nan, np.nan, 0, 0, 20, np.nan]]), "roles")[0].all()


def test_camera_projection():
    y = np.full(80, 40.0)
    assert np.allclose(projected(y, np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -5.0]])), 35.0)


def test_ends_only_and_keep_referee():
    x = np.array([[i, 10, 20, 20, 40, 0.9, 1] for i in range(5)])
    f = np.array([[z, z, 1.0, 0.0, 20.0, 0.0] for z in [-1, 1, -1, 1, 1]])
    keep, roles = select(x, f, "roles")
    assert keep.tolist() == [False, True, True, True, True]
    assert all(roles == "referee")


def test_duplicate_needs_larger_box_and_seam():
    x = np.array(
        [
            [0, 100, 250, 134, 340, 0.9, 1],
            [0, 105, 306, 125, 338, 0.6, 2],
            [0, 105, 290, 125, 320, 0.8, 3],
            [1, 105, 306, 125, 338, 0.7, 2],
        ]
    )
    assert tile_fragments(x).tolist() == [False, True, False, False]
