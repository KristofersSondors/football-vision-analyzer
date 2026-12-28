import numpy as np
import pytest
import torch

from football_vision.tracking.temporal_reid import Temporal, predict, sequence


def sample():
    rows = np.array([[t, t, 1, t + 12, 41, 0.8, 1 if t < 30 else 2] for t in range(0, 60, 6)])
    return rows, np.ones((10, 1), np.float32)


def test_order_and_motion():
    r, v = sample()
    x = sequence(r, v, [[4, 3, 2, 1, 0]], [[5, 6, 7, 8, 9]])
    assert x.shape == (1, 5, 12)
    assert np.allclose(x[0, 1:, 5:7], 0)
    assert Temporal()(torch.from_numpy(x)).shape == (1,)
    with pytest.raises(ValueError):
        sequence(r, v, [[4, 3, 2, 1, 0]], [[4, 6, 7, 8, 9]])


@pytest.mark.parametrize("value,links", [(6.0, 1), (-1.0, 0)])
def test_forward_join(value, links):
    r, v = sample()
    result = predict(r, np.arange(len(r)), v, lambda x: torch.full((len(x),), value))
    out, stats = result["strict"]
    assert stats["links"] == links
    assert np.array_equal(out[:, :6], r[:, :6])
    assert len(set(out[:, 6])) == 2 - links


def test_missing_features_leave_track_unchanged():
    r, v = sample()
    result = predict(r, np.arange(2), v[:2], Temporal())
    assert all(np.array_equal(out, r) for out, _ in result.values())
