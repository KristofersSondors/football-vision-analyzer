"""Offline fusion. Only predictions enter candidate selection."""

import itertools
import json

import numpy as np
from audit_switches_v14 import CLIPS, ROOT, group, iou, match
from score_large_v19 import compare_events, sha, transitions

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities

BASE = ROOT / "crossing-repair-v16"
LARGE = ROOT / "football-large-v19"
OUT = ROOT / "fusion-v20"


def support(x, y):
    # Unique strong one-to-one anchors and overlap of candidate boxes with Small.
    anchors = {}
    overlap = np.ones(len(y))
    frames = group(x, 0)
    for t, j in group(y, 0).items():
        i = frames[t]
        if not i:
            overlap[j] = 0
            continue
        z = iou(x[i, 1:5], y[j, 1:5])
        overlap[j] = z.max(0)
        for a, b in zip(*np.where(z >= 0.65)):
            if (z[a] > 0.4).sum() == 1 and (z[:, b] > 0.4).sum() == 1:
                anchors[i[a]] = int(y[j[b], 6])
    return anchors, overlap


def fuse(x, y, z, strict, link_only=False, guard=False):
    tracks = group(x, 6)
    anchors, overlap = support(x, y)
    confirm, _ = support(x, z)
    paths = {k: {int(y[i, 0]): i for i in ix} for k, ix in group(y, 6).items()}
    second = {k: {int(z[i, 0]): i for i in ix} for k, ix in group(z, 6).items()}
    joins = []
    fill = []
    parent = {k: k for k in tracks}
    occupied = set()

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    def vote(ix, table, n):
        votes = {table[i] for i in ix if i in table}
        if len(votes) == 1 and sum(i in table for i in ix) >= n:
            return votes.pop()

    def bridge(left, right, same):
        a, b = left[-1], right[0]
        u, v = int(x[a, 0]), int(x[b, 0])
        if v - u > 60 or (same and v - u > 12):
            return
        n = 3 if same else 5
        left = [i for i in left if x[i, 0] > u - 15]
        right = [i for i in right if x[i, 0] < v + 15]
        k = vote(left, anchors, n)
        if k is None or k != vote(right, anchors, n) or anchors.get(a) != k or anchors.get(b) != k:
            return
        path = paths[k]
        ts = [t for t in range(u, v + 1) if t in path]
        if max(np.diff(ts)) > (3 if strict else 7) or len(ts) < 0.65 * (v - u + 1):
            return
        if strict:
            h = vote(left, confirm, n)
            if h is None or h != vote(right, confirm, n):
                return
            check = second[h]
            if any(
                t not in check or iou(y[[path[t]], 1:5], z[[check[t]], 1:5])[0, 0] < 0.65
                for t in ts
            ):
                return
        mid = [path[t] for t in ts[1:-1]]
        if any(overlap[i] > 0.35 for i in mid):
            return
        for i, j in itertools.pairwise(ts):
            p, q = y[[path[i], path[j]], 1:5]
            if np.linalg.norm((p[:2] + p[2:] - q[:2] - q[2:]) / 2) > (p[3] - p[1]) * (
                0.45 + 0.22 * (j - i)
            ):
                return
        if not same:
            s, d = int(x[a, 6]), int(x[b, 6])
            parent[d] = root(s)
            joins.append([u, v, s, d])
        for i in mid:
            if overlap[i] < 0.18 and y[i, 5] >= (0.75 if strict else 0.55) and i not in occupied:
                occupied.add(i)
                fill.append([*y[i, :6], x[a, 6]])

    if link_only:

        def key(ix):
            return tuple(
                vote(ix, table, 4) for table in ((anchors, confirm) if strict else (anchors,))
            )

        for ix in sorted(tracks.values(), key=lambda g: x[g[-1], 0]):
            u = int(x[ix[-1], 0])
            pair = key(ix[-10:])
            if None in pair:
                continue
            opts = [g for g in tracks.values() if 0 < x[g[0], 0] - u <= 150 and key(g[:10]) == pair]
            if not opts:
                continue
            g = min(opts, key=lambda r: x[r[0], 0])
            v = int(x[g[0], 0])
            s, d = int(x[ix[-1], 6]), int(x[g[0], 6])
            if guard and (v - u > 25 or min(len(ix), len(g)) < 10):
                continue
            if parent[d] != d or any(u < x[i, 0] < v and k == pair[0] for i, k in anchors.items()):
                continue
            parent[d] = root(s)
            joins.append([u, v, s, d])
        rows = x.copy()
        rows[:, 6] = [root(int(k)) for k in rows[:, 6]]
        return rows, joins, []
    starts = {}
    for ix in tracks.values():
        if ix[0] in anchors:
            starts.setdefault(anchors[ix[0]], []).append(ix)
        for j in np.flatnonzero(np.diff(x[ix, 0]) > 1) + 1:
            bridge(ix[max(0, j - 8) : j], ix[j : j + 8], True)
    for ix in sorted(tracks.values(), key=lambda g: x[g[-1], 0]):
        a = ix[-1]
        options = [q for q in starts.get(anchors.get(a), []) if 0 < x[q[0], 0] - x[a, 0] <= 60]
        if options:
            q = min(options, key=lambda g: x[g[0], 0])
            if parent[int(x[q[0], 6])] == x[q[0], 6]:
                bridge(ix[-8:], q[:8], False)
    result = np.vstack([x, np.asarray(fill).reshape(-1, 7)])
    result[:, 6] = [root(int(k)) for k in result[:, 6]]
    return result[result[:, 0].argsort(kind="stable")], joins, fill


def score(rows, gt):
    ids, idx, _ = match(gt[:, :, 1:5], rows)
    truth = {f: [(int(r[5]), r[1:5].tolist()) for r in batch] for f, batch in enumerate(gt)}
    records = [
        Detection(
            str(i), int(f), f / 25, "player", float(c), BoundingBox(l, t, r, b), track_id=int(k)
        )
        for i, (f, l, t, r, b, c, k) in enumerate(rows)
    ]
    metrics = evaluate_identities(
        records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
    )
    assert metrics["CLR_TP"] == (ids >= 0).sum() and metrics["evaluated_frames"] == 3000
    metrics["precision"] = metrics["CLR_TP"] / len(rows)
    return (
        metrics,
        transitions(rows, idx),
        {
            (int(rows[i, 0]), int(rows[i, 6])): int(j + 1)
            for t, j in zip(*np.where(idx >= 0))
            for i in [idx[t, j]]
        },
    )


def run(m):
    OUT.mkdir(exist_ok=True)
    file = f"{m}-direction-pred.npy"
    saved = json.loads((LARGE / f"{m}-scores.json").read_text())
    for p, key in [(BASE, "small"), (LARGE, "large"), (LARGE / "threshold40", "large")]:
        assert (
            sha(p / file)
            == json.loads(((p if p != BASE else LARGE) / f"{m}-scores.json").read_text())[key][
                "sha256"
            ]
        )
    x, y, z = [np.load(p / file) for p in (BASE, LARGE, LARGE / "threshold40")]
    gt = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")["gt"].reshape(3000, 22, 6)
    base, old, owner = score(x, gt)
    assert base["IDSW"] == saved["small"]["metrics"]["IDSW"]
    for name in ("short", "short_single", "consensus", "dual", "single"):
        rows, joins, fill = fuse(
            x,
            y,
            z,
            name not in ("single", "short_single"),
            name not in ("dual", "single"),
            name.startswith("short"),
        )
        print(m, name, len(joins), len(fill), flush=True)
        metrics, new, _ = score(rows, gt)
        delta = {k: compare_events(old[k], new[k]) for k in old}
        audit = []
        for u, v, s, d in joins:

            def majority(t, k, step):
                votes = [owner[t + i * step, k] for i in range(12) if (t + i * step, k) in owner]
                for a in set(votes):
                    if votes.count(a) >= 3 and votes.count(a) > len(votes) / 2:
                        return a

            audit.append(
                [
                    u,
                    v,
                    s,
                    d,
                    owner.get((u, s)),
                    owner.get((v, d)),
                    majority(u, s, -1),
                    majority(v, d, 1),
                ]
            )
        print(
            {k: metrics[k] for k in ("IDSW", "precision", "CLR_FN", "CLR_FP", "IDF1")},
            [(k, len(v["new"]), len(v["removed"])) for k, v in delta.items()],
            audit[:4],
            flush=True,
        )
        np.save(OUT / f"{m}-{name}.npy", rows)
        (OUT / f"{m}-{name}.json").write_text(
            json.dumps(
                {
                    "baseline": base,
                    "metrics": metrics,
                    "joins": audit,
                    "added": fill,
                    "changes": delta,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    for m in CLIPS:
        run(m)
