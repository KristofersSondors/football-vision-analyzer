"""Fine-tune a ReID projection on crossings with other-time clean references."""

import json

import numpy as np
import torch
from mine_reid_v13 import OUT, sha
from torch.nn import functional as F
from train_reid_v12 import ROOT, TRAIN, fit, load_training, retrieval


def prepare(pool, pairs, vectors):
    x, y, f, original = pool
    refs = []
    for frame, i, j, *_ in pairs:
        targets = []
        for pid in (i, j):
            idx = np.flatnonzero((y == pid) & original & (np.abs(f - frame) > 25))
            if not len(idx):
                raise ValueError("missing separate-time reference")
            # Balance poses across the entire match.
            targets.append(x[idx].mean(0))
        refs.append(torch.stack(targets))
    return torch.from_numpy(vectors), F.normalize(torch.stack(refs), dim=-1), pairs


def compare(w, query, ref):
    a = F.normalize(F.linear(query, w), dim=-1)
    b = F.normalize(F.linear(ref, w), dim=-1)
    scores = a @ b.transpose(1, 2)
    return scores.diagonal(dim1=1, dim2=2) - scores.flip(-1).diagonal(dim1=1, dim2=2)


def adapt(initial, data):
    torch.manual_seed(1713)
    rng = np.random.default_rng(1713)
    w = torch.nn.Parameter(initial.clone())
    opt = torch.optim.AdamW([w], lr=0.00022, weight_decay=0.002)
    history = []
    for _ in range(10):
        losses = []
        for _ in range(14):
            for q, r, pairs in data.values():
                groups = [np.flatnonzero(pairs[:, 3] == v) for v in (1, 0)]
                take = np.r_[rng.choice(groups[0], 36), rng.choice(groups[1], 12)]
                batch = q[take]
                delta = compare(w, F.dropout(batch, 0.08, True), r[take])
                loss = (
                    F.softplus(14 * (0.04 - delta)).mean()
                    + 0.7 * F.softplus(-12 * delta.sum(1)).mean()
                )
                z = F.normalize(F.linear(batch, w), dim=-1)
                teacher = F.normalize(F.linear(batch, initial), dim=-1)
                loss = loss + 0.6 * (1 - (z * teacher).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return w.detach(), history


def evaluate(pool, w, data):
    q, r, pairs = data
    d = compare(w, q, r).sum(1).numpy()
    result = {"clean": retrieval(pool, w)}
    for label, mask in [
        ("all", np.ones(len(d), bool)),
        ("teammates", pairs[:, 3] == 1),
        ("teammate_cross", (pairs[:, 3] * pairs[:, 5]) == 1),
        ("teammate_overlap", (pairs[:, 3] * pairs[:, 4]) == 1),
    ]:
        result[label] = [int((d[mask] > 0).sum()), int(mask.sum())]
    return result


def main():
    torch.set_num_threads(3)
    pools, info, digest = load_training()
    mined = json.loads((OUT / "mining.json").read_text())
    hard = {}
    for m in TRAIN:
        p = OUT / f"{m}-hard.npz"
        assert sha(p) == mined[m]["sha256"] and mined[m]["encoder"] == digest
        with np.load(p) as a:
            hard[m] = prepare(pools[m], a["pairs"], a["vectors"])
    folds = {}
    for hold in TRAIN:
        train = {k: v for k, v in pools.items() if k != hold}
        base, _ = fit(train)
        learned, _ = adapt(base, {k: hard[k] for k in train})
        folds[hold] = {
            k: evaluate(pools[hold], w, hard[hold]) for k, w in [("v12", base), ("v13", learned)]
        }
        print(hold, folds[hold], flush=True)
    prev = ROOT / "football-reid-v12"
    path = prev / "football-projection.npy"
    assert sha(path) == json.loads((prev / "training.json").read_text())["sha256"]
    final, losses = adapt(torch.from_numpy(np.load(path)), hard)
    file = OUT / "hard-projection.npy"
    np.save(file, final.numpy())
    report = {
        "encoder": digest,
        "seed": 1713,
        "training": info,
        "validation": folds,
        "loss": losses,
        "sha256": sha(file),
        "initial": sha(path),
    }
    (OUT / "training.json").write_text(json.dumps(report, indent=2))
    print(losses, flush=True)


if __name__ == "__main__":
    main()
