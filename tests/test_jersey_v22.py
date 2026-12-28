from join_v22 import jersey


def test_independent_frames():
    pair = [(11, 0.95), (11, 0.99)]
    assert jersey([pair] * 2) is None
    assert jersey([pair] * 3) == 11
    assert jersey([[(11, 0.95), (12, 0.92)]] * 5) is None
    assert jersey([pair] * 3 + [[(8, 0.99)]] * 2) is None
    assert jersey([[(3, 0.5)]] * 6) is None
