"""Evaluate short ID corrections supported by bidirectional image motion."""

import json

import numpy as np
import score_groups_v17 as scoring
from flow_v28 import CLIPS, OUT, REF, sha


def correct(x, candidates, limit, margin, quality, mode):
    choices = []
    for i, a, b, p, q, err, left, right, prev, nxt in candidates:
        target = max(left[0], right[0])
        if target > limit or min(left[1], right[1]) < quality or err > 0.22:
            continue
        donor = [s[0] for j, s in [(p, prev), (q, nxt)] if j >= 0 and s[1] >= quality]
        if mode == "jump":
            if len(donor) != 2 or x[q, 0] - x[p, 0] != 2:
                continue
            centers = (x[[p, q], 1:3] + x[[p, q], 3:5]) / 2
            if np.linalg.norm(centers[0] - centers[1]) > 0.18 * (x[i, 4] - x[i, 2]):
                continue
        if mode == "two" and len(donor) != 2:
            continue
        if mode == "tip" and p >= 0 and q >= 0:
            continue
        if mode != "tip" and not donor:
            continue
        if any(s[1] < quality for j, s in [(p, prev), (q, nxt)] if j >= 0):
            continue
        gain = min(donor, default=0.3) - target
        if mode == "mean":
            if len(donor) != 2:
                continue
            gain = np.mean(donor) - (left[0] + right[0]) / 2
        if gain < margin:
            continue
        choices.append((gain, i, a, b))
    y = x.copy()
    moves = []
    used = set()
    for gain, i, a, b in sorted(choices, reverse=True):
        k, l = int(x[i, 6]), int(x[a, 6])
        f = int(x[i, 0])
        if any((j, t) in used for j in (k, l) for t in range(int(x[a, 0]), int(x[b, 0]) + 1)):
            continue
        used.update([(k, f), (l, f)])
        y[i, 6] = l
        moves.append([i, k, l, f, gain])
    return y, {"moves": moves}


def generate(m):
    path = REF / f"{m}-guarded-pred.npy"
    x = np.load(path)
    d = json.loads((OUT / f"{m}-flow.json").read_text())
    assert d["sha256"] == sha(path)
    runs = {"direction": (x, {"moves": []})}
    for mode, cfg in [
        ("jump", (0.10, 0.25, 0.30, "jump")),
        ("mean", (0.2, 0.08, 0.35, "mean")),
        ("relaxed", (0.24, 0.01, 0.3, "either")),
        ("strict", (0.09, 0.1, 0.5, "two")),
        ("paired", (0.12, 0.06, 0.4, "two")),
        ("tip", (0.10, 0.08, 0.45, "tip")),
        ("loose", (0.15, 0.03, 0.35, "either")),
    ]:
        runs[mode] = correct(x, d["candidates"], *cfg)
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=REF, reference_key="guarded")
