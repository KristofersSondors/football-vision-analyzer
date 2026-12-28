"""Reproduce CLEAR assignments and trace frozen-box switch events."""

import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.evaluation.player_identity import box_iou_matrix as iou
from football_vision.tracking.observed_gap_trial import group

ROOT = Path("outputs/player-tracking")
BASE = ROOT / "football-reid-v14"
OUT = ROOT / "switch-audit-v14"
CLIPS = ("118575", "132831")
TH = 0.5 - np.finfo(float).eps


def match(gt, rows):
    frames = group(rows, 0)
    ids = np.full(gt.shape[:2], -1, int)
    best = np.zeros_like(ids, float)
    idx = np.full_like(ids, -1)
    prev = ids[0].copy()
    for t, b in enumerate(gt):
        ix = np.array(frames.get(t, []), int)
        if not len(ix):
            continue
        r = rows[ix]
        assert len(set(r[:, 6])) == len(r) and min(r[:, 6]) >= 0
        sim = iou(b, r[:, 1:5])
        best[t] = sim.max(1)
        cost = np.where(sim >= TH, sim + 1000 * (prev[:, None] == r[:, 6]), 0)
        a, c = linear_sum_assignment(-cost)
        ok = cost[a, c] > 0
        idx[t, a[ok]] = ix[c[ok]]
        ids[t, a[ok]] = r[c[ok], 6]
        prev = ids[t]
    return ids, idx, best


def audit(m):
    data = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")
    rows = np.load(BASE / f"{m}-guarded-pred.npy")
    gt = data["gt"].reshape(3000, 22, 6)
    assert np.all(gt[:, :, 5] == np.arange(1, 23)) and np.all(
        gt[:, :, 0] == np.arange(3000)[:, None]
    )
    boxes = gt[:, :, 1:5]
    ids, idx, best = match(boxes, rows)
    stages = {}
    for key in ["raw", "nms", "field", "merged"]:
        x = data[key]
        stages[key] = np.zeros_like(best)
        for t, ix in group(x, 0).items():
            stages[key][t] = iou(boxes[t], x[ix, 1:5]).max(axis=1)
    tracks = group(rows, 6)
    times = {k: set(rows[ix, 0].astype(int)) for k, ix in tracks.items()}
    owners = {k: Counter() for k in tracks}
    for t, j in zip(*np.where(ids >= 0)):
        owners[ids[t, j]][j] += 1
    events = []
    for j in range(22):
        frames = np.flatnonzero(ids[:, j] >= 0)
        labels = ids[frames, j]
        runs = np.split(frames, np.flatnonzero(np.diff(labels)) + 1)
        for n, (left, right) in enumerate(itertools.pairwise(runs)):
            a, b = int(left[-1]), int(right[0])
            u, v = int(ids[a, j]), int(ids[b, j])
            gap = b - a - 1
            old, new = times[u], times[v]
            window = slice(max(0, a - 4), min(3000, b + 5))
            target = boxes[window, j]
            others = np.delete(boxes[window], j, axis=1)
            inter = np.maximum(
                0,
                np.minimum(target[:, None, 2:], others[:, :, 2:])
                - np.maximum(target[:, None, :2], others[:, :, :2]),
            ).prod(2)
            overlap = (inter / (target[:, 2:] - target[:, :2]).prod(1)[:, None]).max()
            sub = slice(a + 1, b)
            missing = {k: int((v1[sub, j] < TH).sum()) for k, v1 in stages.items()}
            path = "disjoint" if max(old) < min(new) else "coexist" if old & new else "interleaved"
            if not gap:
                reason = "consecutive"
            elif np.all(best[sub, j] >= TH):
                reason = "competing_match"
            elif missing["raw"]:
                reason = "raw_gap"
            elif missing["nms"]:
                reason = "nms_gap"
            elif missing["field"]:
                reason = "field_gap"
            elif missing["merged"]:
                reason = "merge_gap"
            else:
                reason = "later_gap"
            reverse = any(ids[a, k] == v and ids[b, k] == u for k in range(22))
            events.append(
                dict(
                    clip=m,
                    player=j + 1,
                    previous=a,
                    frame=b,
                    seconds=b / 25,
                    old=u,
                    new=v,
                    gap=gap,
                    reason=reason,
                    **missing,
                    final_missing=int((best[sub, j] < TH).sum()),
                    structure=path,
                    overlap=round(float(overlap), 4),
                    reverse=int(reverse),
                    left=len(left),
                    right=len(right),
                    returns=int(n + 2 < len(runs) and ids[runs[n + 2][0], j] == u),
                    old_end=max(old),
                    new_start=min(new),
                    old_rows=len(old),
                    new_rows=len(new),
                    old_support=owners[u][j],
                    new_support=owners[v][j],
                    pure=int(set(owners[u]) == set(owners[v]) == {j}),
                    before_row=int(idx[a, j]),
                    after_row=int(idx[b, j]),
                )
            )
    score = json.loads((BASE / f"{m}-scores.json").read_text())["guarded"]
    tp = int((ids >= 0).sum())
    assert (len(events), tp, ids.size - tp, len(rows) - tp) == tuple(
        score[k] for k in ("IDSW", "CLR_TP", "CLR_FN", "CLR_FP")
    )
    np.savez(OUT / f"{m}-matches.npz", ids=ids, idx=idx)
    print(m, Counter(e["reason"] for e in events), Counter(e["structure"] for e in events))
    return events


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    records = [e for m in CLIPS for e in audit(m)]
    with (OUT / "events.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
