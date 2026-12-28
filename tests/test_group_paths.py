import numpy as np
import pytest

from football_vision.tracking.group_paths import Graph, rewire


def three():
    # Three tracks passing through one region. Appearance cycles after the gap.
    r = np.array([[f, 10, 0, 24, 40, 0.9, k] for f in range(41) if f != 20 for k in range(3)])
    ids = np.array([(int(k) + int(f > 20)) % 3 for f, *_, k in r])
    colors = np.zeros((len(r), 10))
    return r, Graph(r, colors, dict(enumerate(np.eye(3)[ids]))), ids


def test_three_player_permutation():
    r, g, ids = three()
    assert any(len(c) == 3 for c in g.groups)
    for links in (g.group_links(0.5, 0.7), g.global_links(0.5, 0.7, 1.0)):
        x, _ = rewire(r, links)
        assert np.array_equal(x[:, :6], r[:, :6])
        assert np.array_equal(x[:, 6], ids)
        assert len(links) == 3


def test_no_evidence_no_change():
    r, _, _ = three()
    g = Graph(r, np.zeros((len(r), 10)), {})
    assert not g.group_links(0.2, 0.7)
    assert not g.global_links(0.2, 0.7, 1.0)
    assert np.array_equal(r, rewire(r, {})[0])


def test_protected_slots():
    r, _, _ = three()
    for links in ({0: 4}, {5: 1}, {0: 3, 1: 3}, {0: 3, 1: 5}):
        with pytest.raises(ValueError):
            rewire(r, links)


def test_global_disjoint_gap():
    r = np.array([[f, 10, 0, 24, 40, 0.9, int(f >= 20)] for f in range(40)])
    g = Graph(r, np.zeros((len(r), 10)), dict(enumerate(np.ones((len(r), 1)))))
    links = g.global_links(0.2, 0.75, 1)
    assert links == {19: 20}
    assert (rewire(r, links)[0][:, 6] == 0).all()


def test_consensus_requires_complete_cycle():
    from football_vision.tracking.group_paths import consensus

    r = np.array(
        [
            [f, 10, 0, 24, 40, 0.9, k]
            for f in range(41)
            for k in range(3)
            if k == 0 or not 17 <= f < 20
        ]
    )
    g = Graph(r, np.zeros((len(r), 10)), {})
    ends = [max(i for i in v if r[i, 0] < 20) for v in g.tracks.values()]
    starts = [g.succ[a] for a in ends]
    links = dict(zip(ends, starts[1:] + starts[:1]))
    assert consensus(g, links, links, "split") == links
    assert consensus(g, links, links, "merge") == {}
    assert consensus(g, links, {ends[0]: starts[1]}, "either") == {}
    assert not consensus(g, links, {}, "either")
