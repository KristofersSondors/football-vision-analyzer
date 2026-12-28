import numpy as np

from football_vision.tracking.pitch_roles import select, stabilize, turf


def test_adaptive_field():
    image = np.zeros((100, 200, 3), np.uint8)
    assert turf(image) is None
    image[30:] = [45, 135, 58]
    image[50:66, 80:92] = [10, 20, 200]
    mask, _ = turf(image)
    assert mask[55, 85] and not mask[15, 85]


def test_projection_and_cut():
    raw = np.zeros((100, 200), np.uint8)
    raw[40:, 30:150] = 1
    shifted = np.roll(raw, 5, axis=1)
    cam = {"transform": [[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]]}
    assert np.allclose(stabilize(shifted, cam, raw.astype("f")), shifted)
    assert stabilize(None, cam, None) is None
    assert np.array_equal(stabilize(raw, cam, 1.0 - raw.astype("f")), raw)


def data():
    x = np.array([[t, 80, 40, 120, 105, 0.9, 1] for t in range(24)])
    f = np.zeros((len(x), 14))
    f[:, 0:3] = 1
    return x, f


def test_no_bridge_or_lost_context():
    x, f = data()
    f[:, :2] = 0.25
    f[6:10, :3] = [-1, -1, 0]
    f[0, :3] = [-1, -1, 0]
    keep, *_ = select(x, f, "visibility")
    assert np.array_equal(keep, np.arange(1, len(x)))
    assert len(select(x, np.full_like(f, np.nan), "visibility")[0]) == len(x)


def test_stationary_off_field():
    x, f = data()
    f[:, :3] = [-0.4, -0.4, 0.15]
    keep, roles, _ = select(x, f, "visibility")
    assert not len(keep) and set(roles) == {"sideline"}


def test_keeper_protected():
    x, f = data()
    f[:, 5] = 0.9
    f[:, 10] = 0.9
    f[0, :3] = [-0.4, -0.4, 0.15]
    keep, roles, _ = select(x, f, "visibility")
    assert len(keep) == len(x) and set(roles) == {"keeper_candidate"}
