"""Filter the offline observed-gap proposals without inventing or moving boxes."""

from collections import Counter

import numpy as np

from football_vision.tracking.observed_gap_trial import group, iou


def kit_votes(features, reliable):
    """Two per-clip team prototypes from chromaticity. Abstain on uncertain kits."""
    shirts = features[:, 1:4]
    chroma = shirts - shirts.mean(1, keepdims=True)
    colors = np.column_stack((chroma, shirts.mean(1) * 0.20))
    train = colors[reliable & (features[:, 0] > 0.40)]
    if len(train) < 50:
        return np.zeros(len(colors), int)
    # Start on opposite sides of the dominant chromatic axis.
    v = np.linalg.eigh(np.cov(train.T))[1][:, -1]
    projection = train @ v
    centers = np.array(
        [
            np.median(train[projection <= np.percentile(projection, 20)], 0),
            np.median(train[projection >= np.percentile(projection, 80)], 0),
        ]
    )
    for _ in range(12):
        labels = np.linalg.norm(train[:, None] - centers, axis=2).argmin(1)
        if min(np.bincount(labels, minlength=2)) < 0.1 * len(train):
            return np.zeros(len(colors), int)
        centers = np.array([train[labels == j].mean(0) for j in range(2)])
    dist = np.linalg.norm(colors[:, None] - centers, axis=2)
    separation = np.linalg.norm(centers[0] - centers[1])
    good = (
        (np.abs(dist[:, 0] - dist[:, 1]) > 0.28 * separation)
        & (dist.min(1) < 0.72 * separation)
        & (features[:, 0] > 0.27)
    )
    return np.where(good & (separation >= 25), dist.argmin(1) * 2 - 1, 0)


def consensus(votes):
    valid = votes[votes != 0]
    return int(np.sign(valid.sum())) if len(valid) >= 3 and abs(valid.mean()) >= 0.6 else 0


def persistent_background(rows, foreground):
    """Reject only long, nearly static runs matching the temporal background."""
    mask = np.zeros(len(rows), bool)
    for indices in group(rows, 6).values():
        ix = np.asarray(indices)
        frames = rows[ix, 0]
        mid = (rows[ix, 1:3] + rows[ix, 3:5]) / 2
        for n in np.where(foreground[ix] < 0.2)[0]:
            start, end = np.searchsorted(frames, [frames[n] - 50, frames[n] + 51])
            if end - start < 24 or frames[end - 1] - frames[start] < 40:
                continue
            if np.mean(foreground[ix[start:end]] < 0.20) < 0.78:
                continue
            scale = rows[ix[n], 4] - rows[ix[n], 2]
            if np.linalg.norm(np.std(mid[start:end], axis=0)) < 0.18 * scale:
                mask[ix[n]] = True
    return mask


def prepare(rows, base, feat):
    original = {tuple(r[:6]): int(r[6]) for r in base}
    prior = np.array([original.get(tuple(r[:6]), -1) for r in rows])
    assert (prior >= 0).sum() == len(base)
    votes = kit_votes(feat, (prior >= 0) & (rows[:, 5] >= 0.55))
    bg = persistent_background(rows, feat[:, 0])
    return prior, votes, bg


def refine(rows, feat, context, background=True, appearance=True, teams=True, confidence=True):
    prior, votes, bg = context
    result = rows.copy()
    kept = np.ones(len(rows), bool)
    stats = Counter()
    for indices in group(rows, 6).values():
        ix = np.array(indices)
        anchor = ix[prior[ix] >= 0]
        # Undo a newly created fragment link only on conflicting team consensus.
        last = None
        last_team = 0
        for old in dict.fromkeys(prior[anchor]):
            block = anchor[prior[anchor] == old]
            team = consensus(votes[block[:15]])
            if last is None or (teams and team * last_team < 0):
                if last is not None:
                    stats["vetoed_links"] += 1
                last = old
            result[block, 6] = last
            last_team = consensus(votes[block[-15:]])
        for i in ix[prior[ix] < 0]:
            pos = np.searchsorted(anchor, i)
            left, right = anchor[pos - 1], anchor[pos]
            result[i, 6] = result[left, 6]
            before = anchor[max(0, pos - 8) : pos]
            after = anchor[pos : pos + 8]
            if background and (bg[i] or feat[i, 0] < 0.24):
                kept[i] = False
                stats["scene"] += 1
                continue
            if teams:
                l, r = consensus(votes[before]), consensus(votes[after])
                if (
                    result[left, 6] != result[right, 6]
                    or l * r < 0
                    or min(l * votes[i], r * votes[i]) < 0
                ):
                    kept[i] = False
                    stats["kit"] += 1
                    continue
            refs = np.array([np.median(feat[side, 1:], 0) for side in (before, after)])
            distances = np.linalg.norm((refs - feat[i, 1:]).reshape(2, 3, 3), axis=2) @ np.array(
                [0.55, 0.3, 0.15]
            )
            if appearance and (distances.mean() > 46 or distances.min() > 38):
                kept[i] = False
                stats["appearance"] += 1
                continue
            if confidence:
                dt = rows[right, 0] - rows[left, 0]
                box = (
                    rows[left, 1:5]
                    + (rows[right, 1:5] - rows[left, 1:5]) * (rows[i, 0] - rows[left, 0]) / dt
                )
                alignment = iou(box, rows[i : i + 1])[0]
                support = min(np.median(rows[before, 5]), np.median(rows[after, 5]))
                score = (
                    0.45 * alignment
                    + 0.25 * min(1, support / 0.7)
                    + 0.15 * min(1, rows[i, 5] / 0.35)
                    + 0.15 * (1 - dt / 20)
                )
                if score < 0.735:
                    kept[i] = False
                    stats["confidence"] += 1
    if background:
        remove = bg & (prior >= 0)
        stats["baseline_scene"] = int(remove.sum())
        kept[remove] = False
    stats["accepted_additions"] = int(np.sum(kept & (prior < 0)))
    stats["classified"] = int(np.sum(votes != 0))
    return result[kept], dict(stats)
