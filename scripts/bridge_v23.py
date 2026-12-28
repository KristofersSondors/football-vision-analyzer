"""Use auxiliary trajectories only to repair short holes inside Small tracks."""

import json
from collections import Counter, defaultdict

import numpy as np
import score_groups_v17 as scoring
from audit_switches_v23 import BASE, CLIPS, ROOT, group, iou
from infer_large_v19 import sha

OUT = ROOT / "bridge-v23"


def support(x, y):
    frames = group(y, 0)
    links = {}
    for t, ix in group(x, 0).items():
        j = frames[t]
        if not j:
            continue
        z = iou(x[ix, 1:5], y[j, 1:5])
        for a, b in enumerate(z.argmax(1)):
            if (
                z[a, b] >= 0.55
                and z[a, b] >= max(np.delete(z[a], b), default=0) + 0.10
                and z[a, b] >= max(np.delete(z[:, b], a), default=0) + 0.10
            ):
                links[ix[a]] = int(y[j[b], 6])
    return links


def generate(m):
    path = BASE / f"{m}-short-pred.npy"
    assert (
        sha(path) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    )
    x = np.load(path)
    maps = []
    for src in ("football-large-v19", "football-large-v19/threshold40", "hard-large-v21"):
        file = ROOT / src / f"{m}-direction-pred.npy"
        assert (
            sha(file)
            == json.loads((file.parent / f"{m}-scores.json").read_text())["large"]["sha256"]
        )
        maps.append(support(x, np.load(file)))
    tracks = group(x, 6)
    times = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    height = x[:, 4] - x[:, 2]
    choices = []
    for k, ix in tracks.items():
        for n in np.flatnonzero((np.diff(times[ix]) > 1) & (np.diff(times[ix]) <= 26)):
            a, b = ix[n : n + 2]
            u, v = times[a], times[b]
            scale = (height[a] + height[b]) / 2
            if np.linalg.norm(xy[b] - xy[a]) > scale * (0.4 + 0.12 * (v - u)):
                continue

            def anchor(s, table, u=u, v=v):
                counts = Counter(table[i] for i in s if i in table and u - 16 <= times[i] <= v + 16)
                if counts:
                    j, num = counts.most_common(1)[0]
                    if num >= 4 and num >= 0.8 * sum(counts.values()):
                        return j

            votes = defaultdict(list)
            candidates = range(*np.searchsorted(times, [u + 1, v]))
            for model, table in enumerate(maps):
                l = anchor(ix[max(0, n - 9) : n + 1], table)
                if l is None or l != anchor(ix[n + 1 : n + 11], table):
                    continue
                for i in candidates:
                    if table.get(i) == l:
                        votes[i].append(model)
            for i, models in votes.items():
                p = xy[a] + (xy[b] - xy[a]) * (times[i] - u) / (v - u)
                err = float(np.linalg.norm(p - xy[i]) / scale)
                if err <= 0.4:
                    choices.append((i, k, models, err))
    runs = {"direction": (x, {"moves": []})}
    for mode in ("any", "both", "tight", "all", "tip", "clean"):
        rows = x.copy()
        moves = []
        occupied = set(zip(times, x[:, 6]))
        for i, k, models, err in sorted(choices, key=lambda a: (-len(a[2]), a[3])):
            if mode != "any" and (2 not in models or len(models) < 2):
                continue
            if mode == "all" and len(models) < 3:
                continue
            if mode == "tight" and err > 0.18:
                continue
            if mode in ("tip", "clean") and (len(models) < 3 or err > 0.1 or x[i, 5] < 0.7):
                continue
            if mode == "tip":
                donor = tracks[int(x[i, 6])]
                if i not in donor[:2] + donor[-2:]:
                    continue
            if (times[i], k) in occupied or rows[i, 6] != x[i, 6]:
                continue
            occupied.add((times[i], k))
            rows[i, 6] = k
            moves.append([int(i), int(k), models, err])
        runs[mode] = (rows, {"moves": moves})
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=BASE, reference_key="short")
