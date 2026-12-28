"""Link nonoverlapping track ends using native crops and optional repeated numbers."""

import json
from collections import Counter

import numpy as np
import score_groups_v17 as scoring
from crops_v22 import CLIPS, OUT, group, reference

from football_vision.tracking.group_paths import rewire


def jersey(readings):
    votes = []
    for pair in readings:
        options = {int(k) for k, c in pair if 1 <= k <= 99 and c >= 0.80}
        if len(options) == 1:
            votes.append(options.pop())
    if votes:
        k, n = Counter(votes).most_common(1)[0]
        if n >= 3 and n >= 0.75 * len(votes):
            return k
    return None


def generate(m):
    x = reference(m)
    with np.load(OUT / f"{m}-reads.npz") as data:
        reads = dict(zip(data["idx"], data["reads"]))
    with np.load(OUT / f"{m}-appearance.npz") as data:
        features = dict(zip(data["idx"], data["vec"]))
    assert features.keys() == reads.keys()
    xy = (x[:, 1:3] + x[:, 3:5]) / 2

    def profile(ix):
        s = [i for i in ix[:60] if i in reads and abs(x[i, 0] - x[ix[0], 0]) <= 75]
        if len(s) < 3:
            return None
        rows = x[ix[:10]]
        dt = rows[:, 0] - rows[0, 0]
        v = (dt - dt.mean()) @ xy[ix[:10]] / np.sum((dt - dt.mean()) ** 2)
        f = np.mean([features[i] for i in s], axis=0)
        return (
            ix[0],
            v,
            f / np.linalg.norm(f),
            jersey([reads[i] for i in s]),
            float(np.median(rows[:, 4] - rows[:, 2])),
        )

    tracks = group(x, 6)
    heads = [p for ix in tracks.values() if (p := profile(ix))]
    tails = [p for ix in tracks.values() if (p := profile(ix[::-1]))]
    candidates = []
    for a, v, f, n, h in tails:
        for b, w, g, r, k in heads:
            dt = x[b, 0] - x[a, 0]
            if not 0 < dt <= 150 or max(h, k) > 1.5 * min(h, k):
                continue
            u = (h + k) / 2
            diff = xy[b] - xy[a]
            if np.linalg.norm(diff) > u * (0.65 + 0.14 * dt):
                continue
            err = np.linalg.norm(diff - (v + w) * dt / 2) / (u * (0.35 + 0.055 * dt))
            sim = float(f @ g)
            candidates.append(
                (float(1 - sim + 0.08 * err + 0.0006 * dt), a, b, n, r, sim, float(err))
            )
    stats = {
        "profiles": len(heads) + len(tails),
        "numbers": [[int(i), n] for i, _, _, n, _ in heads + tails if n is not None],
        "candidates": candidates,
    }
    (OUT / f"{m}-candidates.json").write_text(json.dumps(stats))
    print(m, len(stats["numbers"]), stats["profiles"], len(candidates), flush=True)
    runs = {"direction": (x, {"moves": []})}
    for mode in ("appearance", "numbers", "combined", "strict", "short"):
        links = {}
        ranked = []
        for cost, a, b, n, r, sim, err in candidates:
            agree = n is not None and n == r
            if mode != "appearance" and n and r and n != r:
                continue
            if mode == "numbers" and not agree:
                continue
            bonus = 0.12 if agree and mode != "appearance" else 0
            if sim < 0.70 or err > 2:
                continue
            ranked.append((cost - bonus, a, b))
        for cost, a, b in ranked:
            if cost > (0.15 if mode == "strict" else 0.23):
                continue
            if any(
                (u == a or v == b) and (u, v) != (a, b) and c < cost + 0.06 for c, u, v in ranked
            ):
                continue
            if mode == "short" and x[b, 0] - x[a, 0] > 25:
                continue
            links[a] = b
        runs[mode] = rewire(x, links)
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS:
        scoring.main(m)
