"""Offline group association in overlapping windows with fixed detection boxes."""

import json
from collections import Counter, defaultdict

import numpy as np
import score_groups_v17 as scoring
from audit_switches_v23 import CLIPS, ROOT, group
from infer_large_v19 import sha
from motion_v26 import curve
from scipy.optimize import linear_sum_assignment

BASE = ROOT / "selected-476"
OUT = ROOT / "crossings-v27"


def windows(x):
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    contacts = defaultdict(list)
    for f, ix in group(x, 0).items():
        z = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(z < 0.83, 1))):
            contacts[f].append(tuple(sorted([int(x[ix[a], 6]), int(x[ix[b], 6])])))
    for length in (32, 48, 64):
        for start in range(10, int(x[-1, 0]) - length - 9, 6):
            bypair = defaultdict(list)
            for f in range(start, start + length):
                for pair in contacts.get(f, []):
                    bypair[pair].append(f)
            graph = defaultdict(set)
            for (a, b), hits in bypair.items():
                if len(hits) >= 2:
                    graph[a].add(b)
                    graph[b].add(a)
            unseen = set(graph)
            while unseen:
                stack = [unseen.pop()]
                team = set(stack)
                while stack:
                    for k in graph[stack.pop()]:
                        if k in unseen:
                            team.add(k)
                            unseen.remove(k)
                            stack.append(k)
                if len(team) < 3:
                    continue
                hits = sorted(
                    {
                        f
                        for (a, b), fs in bypair.items()
                        if a in team and b in team and len(fs) >= 2
                        for f in fs
                    }
                )
                if hits[-1] - hits[0] >= 25 and max(np.diff(hits)) <= 10:
                    yield start, start + length - 1, sorted(team)


def assign(cost, original):
    penalized = cost.copy()
    penalized[np.arange(len(original)), original] -= 0.06
    _, target = linear_sum_assignment(penalized)
    return target


def analyze(x, features, groups):
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    tracks = {k: np.array(ix) for k, ix in group(x, 6).items()}
    counts = Counter()
    votes = defaultdict(list)
    usable = 0
    for start, end, team in groups:
        models = {}
        for k in team:
            ix = tracks[k]
            before = ix[(t[ix] < start) & (t[ix] >= start - 24)][-12:]
            after = ix[(t[ix] > end) & (t[ix] <= end + 24)][:12]
            if (
                min(len(before), len(after)) < 6
                or start - t[before[-1]] > 9
                or t[after[0]] - end > 9
            ):
                continue
            profiles = []
            for ids, at in [(before, start - 1), (after, end + 1)]:
                dt = t[ids] - at
                z = dt - dt.mean()
                v = z @ xy[ids] / (z @ z)
                p = xy[ids].mean(0) - v * dt.mean()
                scale = np.median(h[ids])
                err = np.median(np.linalg.norm(xy[ids] - p - dt[:, None] * v, axis=1)) / scale
                profiles.append((p, v, scale, np.median(features[ids, 1:7], axis=0), err))
            (p, v, a, c, e), (q, w, b, d, r) = profiles
            height = (a + b) / 2
            duration = end - start + 2
            drift = np.linalg.norm(q - p - (v + w) * duration / 2) / height
            if (
                max(e, r) > 0.105
                or drift > 0.4 + 0.033 * duration
                or np.linalg.norm(c - d) > 105
                or abs(np.log(a / b)) > 0.35
            ):
                continue
            models[k] = (curve(p, q, v, w, duration, np.arange(1, duration)), height, (c + d) / 2)
        if len(models) < 3:
            continue
        usable += 1
        keys = list(models)
        ids = np.concatenate([tracks[k] for k in keys])
        ids = ids[(t[ids] >= start + 3) & (t[ids] <= end - 3)]
        if not len(ids):
            continue
        costs = []
        spatial = []
        for path, scale, kit in models.values():
            dist = np.linalg.norm(xy[ids] - path[t[ids] - start], axis=1) / scale
            color = np.linalg.norm(features[ids, 1:7] - kit, axis=1) / 245
            spatial.append(dist)
            costs.append(dist + 0.2 * abs(np.log(h[ids] / scale)) + 0.5 * np.minimum(color, 0.65))
        costs = np.array(costs).T
        spatial = np.array(spatial).T
        for local in group(x[ids], 0).values():
            rows = ids[local]
            orig = np.array([keys.index(int(x[i, 6])) for i in rows])
            target = assign(costs[local], orig)
            for i in rows:
                counts[int(i)] += 1
            changed = np.flatnonzero(orig != target)
            if not len(changed):
                continue
            gain = (
                costs[np.array(local)[changed], orig[changed]]
                - costs[np.array(local)[changed], target[changed]]
            )
            err = spatial[np.array(local)[changed], target[changed]]
            if min(gain) < 0.02 or max(err) > 0.29:
                continue
            move = tuple(sorted((int(rows[i]), keys[target[i]]) for i in changed))
            votes[move].append((float(gain.mean()), start, end))
    proposals = []
    for move, vals in votes.items():
        strength = float(np.median([v[0] for v in vals]))
        proposals.append((strength, len(vals), max(counts[i] for i, k in move), move))
    return usable, proposals


def correct(x, proposals, minimum, fraction, margin):
    y = x.copy()
    changes = []
    taken = set()
    for gain, n, total, move in sorted(proposals, reverse=True):
        if n < minimum or n / total < fraction or gain < margin:
            continue
        f = int(x[move[0][0], 0])
        slots = {(f, tid) for i, k in move for tid in (int(x[i, 6]), k)}
        if slots & taken:
            continue
        taken.update(slots)
        for i, k in move:
            y[i, 6] = k
        changes.append([f, gain, n, total, move])
    assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
    return y, {"moves": changes}


def generate(m):
    path = BASE / f"{m}-interior-pred.npy"
    assert (
        sha(path) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    )
    x = np.load(path)
    source = np.load(ROOT / "observed-gap-20261216" / f"{m}-combined-pred.npy")
    features = np.load(ROOT / "recovery-evidence-v1" / f"{m}-features.npy")
    lookup = {tuple(r[:6]): c for r, c in zip(source, features)}
    colors = np.array([lookup[tuple(r[:6])] for r in x])
    groups = list(windows(x))
    usable, choices = analyze(x, colors, groups)
    print(m, len(groups), usable, len(choices), flush=True)
    (OUT / f"{m}-groups.json").write_text(
        json.dumps({"windows": groups, "usable": usable, "choices": choices})
    )
    runs = {"direction": (x, {"moves": []})}
    for name, args in [
        ("unanimous", (3, 1, 0.22)),
        ("majority", (3, 0.6, 0.18)),
        ("repeat", (2, 0.5, 0.15)),
        ("open", (1, 0.25, 0.12)),
    ]:
        runs[name] = correct(x, choices, *args)
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=BASE, reference_key="interior")
