"""Train an appearance metric with within-match hard negatives and temporal pooling."""

import json

import numpy as np
import torch
from features_reid_v38 import names, out, root, sha
from torch.nn import functional as F


def read(name):
    data = np.load(root / name / "features.npz")
    x = data["x"]
    order = np.argsort(x[:, 0])
    return x[order], torch.from_numpy(data["z"][order])


def pools(x):
    return [ix for k in np.unique(x[:, 6]) if len(ix := np.flatnonzero(x[:, 6] == k)) >= 16]


def retrieval(x, z):
    # Query multiple nonoverlapping windows, one gallery template per identity per time.
    gallery = []
    genuine = []
    neg = []
    for start in range(0, int(x[:, 0].max()) - 24, 26):

        def window(t):
            result = {}
            for ix in pools(x):
                ids = ix[(x[ix, 0] >= t) & (x[ix, 0] < t + 24)]
                if len(ids) >= 6:
                    result[x[ix[0], 6]] = F.normalize(z[ids].mean(0), dim=0)
            return result

        a = window(start)
        for lag in (52, 130, 260):
            b = window(start + lag)
            if len(b) < 5:
                continue
            for k in a.keys() & b.keys():
                sims = (torch.stack(list(b.values())) @ a[k]).numpy()
                pos = list(b).index(k)
                gallery.append(1 + int((sims > sims[pos]).sum()))
                genuine.append(sims[pos])
                neg.extend(np.delete(sims, pos))
    r = np.array(gallery)
    return {
        "queries": len(r),
        "rank1": float(np.mean(r == 1)),
        "mrr": float(np.mean(1 / r)),
        "positive": float(np.median(genuine)),
        "negative99": float(np.quantile(neg, 0.99)),
    }


def train():
    torch.set_num_threads(3)
    rng = np.random.default_rng(38)
    torch.manual_seed(38)
    data = [read(n) for n in names]
    groups = [pools(x) for x, _ in data[:-1]]
    vx, vz = data[-1]
    report = {
        "train": {
            n: {
                "crops": len(x),
                "eligible_ids": len(g),
                "used_crops": sum(map(len, g)),
                "labels": sha(root / n / "gt.txt"),
            }
            for n, (x, _), g in zip(names[:-1], data, groups)
        },
        "validation": names[-1],
        "control": retrieval(vx, vz),
        "epochs": [],
    }
    print(report, flush=True)
    W = torch.nn.Parameter(torch.eye(512))
    opt = torch.optim.AdamW([W], lr=0.0008)
    best = -1
    for epoch in range(1, 21):
        for _ in range(24):
            losses = []
            for (_, z), g in zip(data, groups):
                # Two independent sets of six crops per identity, plus individual hard examples.
                ids = np.stack([rng.choice(ix, 12, replace=False) for ix in g])
                v = F.normalize(F.dropout(z[ids], 0.1) @ W, dim=-1)
                a, b = F.normalize(v.reshape(len(g), 2, 6, -1).mean(2), dim=-1).unbind(1)
                s = a @ b.T
                target = torch.arange(len(g))
                losses.append(
                    (F.cross_entropy(s * 25, target) + F.cross_entropy(s.T * 25, target)) / 2
                )
                flat = v.flatten(0, 1)
                sim = flat @ flat.T
                y = target.repeat_interleave(12)
                same = y[:, None] == y
                losses.append(
                    F.relu(
                        0.12 + sim.masked_fill(same, -2).amax(1) - sim.masked_fill(~same, 2).amin(1)
                    ).mean()
                )
            loss = sum(losses) / len(groups)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            stats = retrieval(vx, F.normalize(vz @ W))
            report["epochs"].append(stats)
            if stats["mrr"] > best:
                best = stats["mrr"]
                report["selected"] = epoch
                np.save(out / "projection.npy", W.detach().numpy())
                print(epoch, stats, flush=True)
    report["sha256"] = sha(out / "projection.npy")
    (out / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
