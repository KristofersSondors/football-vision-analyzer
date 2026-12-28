import numpy as np
from occlusion_v24 import apply, confirm, proposals, suppressed


def example():
    return np.array(
        [[t, l, 0, l + 20, 50, c, k] for t in range(13) for l, c, k in [(0, 0.9, 1), (8, 0.8, 2)]],
        float,
    )


def test_two_tracks():
    full = example()
    x = np.delete(full, 13, axis=0)
    candidates = list(proposals(x, full, x))
    assert len(candidates) == 1
    assert len(confirm(x, full, candidates)) == 1
    assert not confirm(x, x, candidates)
    assert np.array_equal(apply(x, candidates * 2, 0.45, 0.6, 0.1, 0.6), full)
    assert not list(proposals(full, full, x))


def test_no_restore():
    full = example()
    assert not len(suppressed(full, full))
    assert not len(suppressed(full[1:2], full[:0]))
    assert not len(suppressed(full[:1], full[1:2]))
    assert not list(proposals(full[::2], full, full[::2]))
