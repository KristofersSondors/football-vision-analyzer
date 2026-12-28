import numpy as np
from temporary_v25 import correct, propose


def test_brief_exchange():
    x = np.array(
        [
            [t, offset, 0, offset + 10, 40, 0.9, k]
            for t in range(32)
            for offset, k in [(0, 1), (18, 2)]
        ],
        float,
    )
    colors = np.zeros((len(x), 7))
    colors[x[:, 6] == 1] = 100
    broken = x.copy()
    broken[30:32, 6] = [2, 1]
    result, _ = correct(broken, propose(broken, colors), 0.12, 0.5, True)
    assert np.array_equal(result, x)
    assert not propose(x, colors)


def test_single_box_abstains():
    x = np.array([[0, 1, 1, 10, 20, 0.8, 1]], float)
    result, stats = correct(x, [(0, 1, 2, [0], 0.6, 0.1)], 0.12, 0.5, True)
    assert np.array_equal(result, x) and not stats["moves"]
