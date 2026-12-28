import numpy as np
import pytest

from football_vision.tracking.local_repair import apply_repairs, kit_proposals, propose


def sample(swap=False):
    data = []
    for f in range(25):
        if swap or f != 12:
            data.append([f, 0, 0, 12, 40, 0.9, 1])
        if swap or f <= 12:
            data.append([f, 25, 0, 37, 40, 0.9, 2])
    x = np.array(data)
    if swap:
        x[x[:, 0] == 12, 6] = [2, 1]
    else:
        x[x[:, 0] == 12, 1:4] = [0, 0, 12]
    return x


@pytest.mark.parametrize("swap", [True, False])
def test_local(swap):
    x = sample(swap)
    old = x.copy()
    y, stats = apply_repairs(x, propose(x))
    assert np.array_equal(old, x)
    assert np.array_equal(x[:, :6], y[:, :6])
    assert len(stats["moves"]) == 1
    assert (y[y[:, 1] == 0, 6] == 1).all()
    assert (y[y[:, 1] == 25, 6] == 2).all()
    assert not apply_repairs(y, propose(y))[1]["moves"]


def test_ambiguous():
    x = sample()
    c = np.ones((len(x), 10))
    assert not kit_proposals(x, c)
    c[(x[:, 6] == 2) & (x[:, 0] != 12), 1:7] = 120
    assert len(kit_proposals(x, c)) == 1


def test_invalid():
    x = sample()
    with pytest.raises(ValueError):
        propose(x[::-1])
    with pytest.raises(ValueError):
        propose(np.vstack([x, x[-1]]))


def test_competing_edits():
    x = sample()
    i = int(np.flatnonzero(x[:, 0] == 12)[0])
    y, s = apply_repairs(x, [("tip", 0.3, [i], 3, [], 2), ("gap", 0.4, [i], 1, [], 2)])
    assert len(s["moves"]) == 1 and y[i, 6] == 1


def test_occlusion_preserves_unrelated_tracks():
    from football_vision.tracking.local_repair import occlusion_proposals

    rows = []
    for f in range(25):
        if f != 12:
            rows.append([f, 0, 0, 12, 40, 0.9, 1])
        x = 0 if f == 12 else 20
        rows.extend([[f, x, 0, x + 12, 40, 0.9, 2], [f, 10, 0, 22, 40, 0.9, 3]])
    r = np.array(rows)
    out, stats = apply_repairs(r, occlusion_proposals(r), 0.2, ("crowd",))
    assert len(stats["moves"]) == 1
    assert np.all(out[out[:, 1] == 0, 6] == 1)
    assert np.all(out[out[:, 1] == 10, 6] == 3)
