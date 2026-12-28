import numpy as np
import pytest

from football_vision.tracking.hard_reid import repair


@pytest.mark.parametrize("switch,sparse", [(True, False), (False, False), (True, True)])
def test_two_sided_exchange(switch, sparse):
    rows = []
    features = {}
    for t in range(61):
        for j in range(2):
            x = (t - 30) * (1 - 2 * j) * 2
            if not sparse or t < 30:
                features[len(rows)] = np.eye(2)[j ^ int(switch and t > 30)]
            rows.append([t, x, 0, x + 10, 30, 0.9, j])
    rows = np.array(rows)
    out, stats = repair(rows, features)
    assert stats["exchanges"] == int(switch and not sparse)
    assert np.array_equal(out[:, :6], rows[:, :6])
    assert len(set(zip(out[:, 0], out[:, 6]))) == len(out)
    assert out[-1, 6] == 1 - int(switch and not sparse)


def test_hard_examples(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from mine_reid_v13 import encounters, teammate

    assert teammate("117092", 2, 3)
    assert not teammate("117092", 1, 6)
    assert not teammate("117092", 2, 6)
    boxes = np.array([[[0, 0, 10, 30], [x, 0, x + 10, 30]] for x in (-20, 7, 20)])
    assert encounters("117092", boxes, 1) == [(0, 1, 0, 1, 1)]
    boxes[1, 1] = boxes[1, 0]
    assert encounters("117092", boxes, 1) == []


def test_separated_references(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import torch
    from train_reid_v13 import compare, prepare

    pairs = np.array([[30, 1, 2, 1, 1, 1]])
    x = torch.eye(2)
    pool = (x, np.array([1, 2]), np.array([4, 56]), np.array([True, True]))
    q, r, _ = prepare(pool, pairs, x[None].numpy())
    assert (compare(x, q, r) > 0).all()
    assert (compare(x, q, r.flip(1)) < 0).all()
    pool[2][0] = 5
    with pytest.raises(ValueError):
        prepare(pool, pairs, x[None].numpy())
