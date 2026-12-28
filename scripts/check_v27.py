"""Second check for proposed group reassignments using local motion and auxiliary tracks."""

import json

import numpy as np
from bridge_v23 import support
from crossings_v27 import BASE, CLIPS, OUT, ROOT, correct, group, scoring, sha


def generate(m):
    p = BASE / f"{m}-interior-pred.npy"
    assert sha(p) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    x = np.load(p)
    proposals = json.loads((OUT / f"{m}-groups.json").read_text())["choices"]
    tracks = {k: np.asarray(ix) for k, ix in group(x, 6).items()}
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    t = x[:, 0]
    maps = []
    for src in ("football-large-v19", "hard-large-v21"):
        file = ROOT / src / f"{m}-direction-pred.npy"
        assert (
            sha(file)
            == json.loads((file.parent / f"{m}-scores.json").read_text())["large"]["sha256"]
        )
        maps.append(support(x, np.load(file)))

    def check(i, k):
        f = t[i]

        def neighbors(key):
            ix = tracks[key]
            return ix[(t[ix] < f) & (t[ix] >= f - 25)][-12:], ix[(t[ix] > f) & (t[ix] <= f + 25)][
                :12
            ]

        def residual(key):
            a, b = neighbors(key)
            if not len(a) or not len(b):
                return np.inf
            l, r = a[-1], b[0]
            pred = xy[l] + (f - t[l]) * (xy[r] - xy[l]) / (t[r] - t[l])
            return np.linalg.norm(xy[i] - pred) / (x[i, 4] - x[i, 2])

        err = residual(k)
        delta = residual(x[i, 6]) - err
        votes = 0
        for table in maps:
            if i not in table:
                continue
            if all(sum(table.get(j) == table[i] for j in side) >= 3 for side in neighbors(k)):
                votes += 1
        return float(err), float(delta), votes

    runs = {"direction": (x, {"moves": []})}
    groups = {key: [] for key in ("local", "supported", "dual", "combined", "swap")}
    for proposal in proposals:
        _gain, n, _total, move = proposal
        tests = [check(i, k) for i, k in move]
        err = max(v[0] for v in tests)
        delta = min(v[1] for v in tests)
        votes = min(v[2] for v in tests)
        if err < 0.16 and delta > 0.075 and n >= 2:
            groups["local"].append(proposal)
        if votes and err < 0.24:
            groups["supported"].append(proposal)
        if votes == 2:
            groups["dual"].append(proposal)
        if votes and err < 0.18 and delta > 0:
            groups["combined"].append(proposal)
        if len(move) > 1 and delta > 0.04 and err < 0.2:
            groups["swap"].append(proposal)
    groups["guarded"] = [p for p in groups["local"] if p in groups["combined"]]
    for name, pool in groups.items():
        runs[name] = correct(x, pool, 1, 0, 0.1)
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT / "checks"
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=BASE, reference_key="interior")
