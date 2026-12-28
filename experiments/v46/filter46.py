import numpy as np


def context(x, z):
    center = (x[:, 1] + x[:, 3]) / 2
    rank = np.zeros(len(x))
    similarity = np.zeros(len(x))
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    for i in np.unique(x[:, 0]):
        t = np.flatnonzero(x[:, 0] == i)
        pos = np.argsort(np.argsort(center[t]))
        rank[t] = np.minimum(pos, len(t) - 1 - pos)
        sim = z[t] @ z[t].T
        similarity[t] = np.sort(sim, axis=1)[:, max(0, len(t) - 4)]
    return rank, similarity


def select(x, g, z, q, s):
    rank, sim = context(x, z)
    drop = np.zeros(len(x), bool)
    roles = {}
    # Dominant shirt colours in the current clip, independent of fixture.
    teams = np.argsort(np.mean(g[:, 21:25] > 0.3, axis=0))[-2:]
    for key in np.unique(x[:, 6]):
        t = np.flatnonzero(x[:, 6] == key)
        a = g[t]
        player, keeper, ref, _staff = np.median(s[t], 0)
        seam = a[:, 8] > 0
        size = a[:, 4]
        quality = np.median(q[t])
        rare = np.median(sim[t])
        depth = np.median(a[:, 16])
        shorts = np.median(a[:, 25])
        full = seam.mean() < 0.3 and np.median(size) > 0.55
        kit = np.median(a[:, 21:25], axis=0)
        unusual = kit.max() > 0.4 and np.argmax(kit) not in teams
        # A saturated kit outside the standard palette may be a keeper
        # even when the appearance classifier votes for an official.
        alternate = (
            len(t) >= 60
            and quality > 0.75
            and np.max(np.median(a[:, 19:25], axis=0)) < 0.15
            and np.median(a[:, 27]) > 80
            and np.mean(rank[t] <= 1) > 0.45
        )
        if (
            alternate
            or len(t) >= 15
            and full
            and rare < 0.14
            and depth > 0.35
            and (keeper > 0.3 or np.mean(rank[t] <= 1) > 0.75)
        ):
            roles[int(key)] = "keeper"
            continue
        if (
            len(t) >= 15
            and full
            and rare < 0.3
            and ref > 0.3
            and np.median(a[:, 20]) > 0.3
            and shorts > 0.1
            and quality < 0.55
        ):
            drop[t] = True
            roles[int(key)] = "official"
            continue
        if (
            len(t) >= 8
            and len(t) <= 40
            and quality < 0.4
            and ref > 0.65
            and shorts > 0.5
            and keeper < 0.3
        ):
            drop[t] = True
            roles[int(key)] = "official"
            continue
        if (
            len(t) >= 90
            and unusual
            and full
            and ref > max(player, 0.4)
            and shorts > 0.6
            and rare < 0.35
            and np.median(rank[t]) >= 2
        ):
            # Protect ambiguous player crossings and a margin on both sides.
            overlap = np.flatnonzero(a[:, 1] > 0.35)
            drop[t] = True
            if len(overlap):
                drop[t[max(0, overlap.min() - 6) : overlap.max() + 7]] = False
            roles[int(key)] = "official"
            continue
        if (
            (len(t) <= 40 or np.median(size) < 0.45)
            and seam.all()
            and quality < 0.08
            and np.median(a[:, 0]) > 0.6
        ):
            drop[t] = True
            continue
        if seam.mean() > 0.9 and quality < 0.3 and np.median(size) < 0.45:
            bad = seam & (size < 0.48)
            if np.quantile(size, 0.9) < 0.48 or ref > 0.55:
                bad = seam
        else:
            bad = seam & (size < 0.43) & (q[t] < 0.18)
        for seq in (np.arange(len(t)), np.arange(len(t))[::-1]):
            for j in seq:
                if not bad[j]:
                    break
                drop[t[j]] = True
    return np.flatnonzero(~drop), roles
