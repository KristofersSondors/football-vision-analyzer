"""Create predictions from frozen tracks before loading development labels."""

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from audit_switches_v14 import BASE, CLIPS, ROOT, match

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking.local_repair import apply_repairs, propose
from football_vision.tracking.observed_gap_trial import group

OUT = ROOT / "local-repair-v15"


def edges(r):
    return {edge for ix in group(r, 6).values() for edge in itertools.pairwise(ix)}


def generate(m):
    ref = np.load(BASE / f"{m}-guarded-pred.npy")
    proposals = propose(ref)
    runs = {"guarded": (ref, {"moves": []})}
    for name, margin, kinds in [
        ("tips", 0.2, ("tip",)),
        ("strict", 0.2, ("tip", "gap", "swap")),
        ("local", 0.12, ("tip", "gap", "swap")),
        ("wide", 0.06, ("tip", "gap", "swap")),
    ]:
        runs[name] = apply_repairs(ref, proposals, margin, kinds)

    from football_vision.tracking.local_repair import kit_proposals

    source = np.load(ROOT / "observed-gap-20261216" / f"{m}-combined-pred.npy")
    colors = np.load(ROOT / "recovery-evidence-v1" / f"{m}-features.npy")
    lookup = {tuple(r[:6]): c for r, c in zip(source, colors)}
    aligned = np.array([lookup[tuple(r[:6])] for r in ref])
    kit = kit_proposals(ref, aligned)
    for margin in (0.1, 0.25, 0.45, 0.65):
        runs[f"kit_{margin}"] = apply_repairs(
            ref,
            [p for p in proposals if p[1] >= 0.2] + [p for p in kit if p[1] >= margin],
            0.1,
            ("tip", "kit", "gap", "swap"),
        )

    from football_vision.tracking.local_repair import occlusion_proposals

    crowd = occlusion_proposals(ref)
    for margin in (0.12, 0.2, 0.3, 0.4):
        runs[f"crowd_{margin}"] = apply_repairs(
            ref,
            [p for p in proposals if p[1] >= 0.2] + [p for p in crowd if p[1] >= margin],
            0.12,
            ("tip", "gap", "swap", "crowd"),
        )
    return runs


def main(m):
    if m not in CLIPS:
        raise ValueError(m)
    OUT.mkdir(exist_ok=True)
    runs = generate(m)
    ref = runs["guarded"][0]
    for name, (x, _) in runs.items():
        assert np.array_equal(ref[:, :6], x[:, :6]) and len(set(zip(x[:, 0], x[:, 6]))) == len(x)
        np.save(OUT / f"{m}-{name}-pred.npy", x)
    gt = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")["gt"].reshape(3000, 22, 6)
    assert np.all(gt[:, :, 5] == np.arange(1, 23))
    truth = {f: [(int(b[5]), list(b[1:5])) for b in batch] for f, batch in enumerate(gt)}
    prev = json.loads((BASE / f"{m}-scores.json").read_text())["guarded"]
    original = edges(ref)
    result = {}
    cache = {}
    for name, (x, stats) in runs.items():
        key = x[:, 6].tobytes()
        if key in cache:
            result[name] = dict(cache[key], **stats)
            continue
        rows = [
            Detection(
                str(i),
                int(f),
                f / 25,
                "player",
                float(conf),
                BoundingBox(l, t, r, b),
                track_id=int(tid),
            )
            for i, (f, l, t, r, b, conf, tid) in enumerate(x)
        ]
        metrics = evaluate_identities(
            rows, truth, list(truth), trackeval_root=Path("outputs/dependencies/TrackEval")
        )
        metrics["precision"] = metrics["CLR_TP"] / (metrics["CLR_TP"] + metrics["CLR_FP"])
        if name == "guarded":
            assert all(
                np.isclose(metrics[k], prev[k])
                for k in ("IDSW", "precision", "CLR_FN", "CLR_FP", "HOTA", "IDF1")
            )
        _, idx, _ = match(gt[:, :, 1:5], x)
        if name == "guarded":
            baseline = idx
        assert (idx >= 0).sum() == metrics["CLR_TP"]
        owner = {idx[t, j]: int(j + 1) for t, j in zip(*np.where(idx >= 0))}
        tracks = group(x, 6)

        def vote(i, tail, tracks=tracks, owner=owner, x=x):
            ix = tracks[x[i, 6]]
            pos = ix.index(i)
            vals = Counter(
                owner[z]
                for z in (ix[max(0, pos - 11) : pos + 1] if tail else ix[pos : pos + 12])
                if z in owner
            )
            if vals:
                who, n = vals.most_common(1)[0]
                if n >= 3 and n > sum(vals.values()) / 2:
                    return who

        joins = []
        for a, b in sorted(edges(x) - original):
            joins.append(
                [
                    int(a),
                    int(b),
                    int(x[a, 0]),
                    int(x[b, 0]),
                    owner.get(a),
                    owner.get(b),
                    vote(a, True),
                    vote(b, False),
                ]
            )

        def status(i, j):
            return "unknown" if i is None or j is None else "agree" if i == j else "conflict"

        direct = dict(Counter(status(z[4], z[5]) for z in joins))
        window = dict(Counter(status(z[6], z[7]) for z in joins))
        result[name] = dict(
            metrics,
            **stats,
            joins=joins,
            direct=direct,
            window=window,
            match_changes=int(np.sum(idx != baseline)),
        )
        cache[key] = result[name]
        print(m, name, metrics["IDSW"], direct, window, stats["moves"][:8], flush=True)
    (OUT / f"{m}-scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
