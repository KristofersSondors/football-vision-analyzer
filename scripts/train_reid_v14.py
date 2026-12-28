"""Learn temporal continuity from adjacent and separated player sequences."""

import json

import numpy as np
import torch
from extract_reid_v14 import OUT, TRAIN, sha
from mine_reid_v13 import teammate

from football_vision.tracking.temporal_reid import Temporal, sequence


def examples(m, manifest):
    path = OUT / f"{m}-seq.npz"
    assert sha(path) == manifest["sha256"]
    with np.load(path) as a:
        rows, vec = a["rows"], a["vectors"]
    grid = np.full((int(rows[:, 0].max()) + 1, 23), -1)
    grid[rows[:, 0].astype(int), rows[:, 6].astype(int)] = np.arange(len(rows))
    rng = np.random.default_rng(int(m))
    pool = []
    for t in np.unique(rows[:, 0]).astype(int):
        ids = np.flatnonzero(grid[t] >= 0)
        r = rows[grid[t, ids]]
        xy = (r[:, 1:3] + r[:, 3:5]) / 2
        h = r[:, 4] - r[:, 2]
        dist = np.linalg.norm(xy[:, None] - xy, axis=2) / np.maximum(h[:, None], h)
        for i, j in zip(*np.where(np.triu(dist < 3.0, 1))):
            pool.append((t, ids[i], ids[j], teammate(m, ids[i], ids[j]), dist[i, j] < 0.65))
    left = []
    right = []
    flags = []
    rng.shuffle(pool)
    pool.sort(key=lambda p: -(int(p[3]) + int(p[4])))
    for t, i, j, same, close in pool:
        g = int(rng.choice([1, 2, 3, 4, 6, 9, 12, 16]))
        a = t - 6 * (g // 2)
        b = a + 6 * g
        if a < 24 or b + 24 >= len(grid):
            continue
        l = grid[a - 6 * np.arange(5)][:, [i, j]].T
        r = grid[b + 6 * np.arange(5)][:, [i, j]].T
        if min(l.min(), r.min()) < 0:
            continue
        left.extend(l[[0, 1, 0, 1]])
        right.extend(r[[0, 1, 1, 0]])
        flags.append([same, close])
        if len(flags) >= 2600:
            break
    x = np.concatenate(
        [
            sequence(rows, vec, left[k : k + 512], right[k : k + 512])
            for k in range(0, len(left), 512)
        ]
    )
    return torch.from_numpy(x).reshape(-1, 4, 5, 12), np.array(flags)


def fit(pools):
    torch.manual_seed(1714)
    model = Temporal()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    target = torch.tensor([1.0, 1.0, 0.0, 0.0])
    history = []
    for _ in range(12):
        losses = []
        for _ in range(36):
            x = torch.cat([v[torch.randint(len(v), (32,))] for v in pools])
            z = model(x.flatten(0, 1)).reshape(-1, 4)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, target.expand_as(z))
            loss = loss + 0.25 * torch.nn.functional.softplus(z[:, 2:] - z[:, :2]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return model.eval(), history


def main():
    torch.set_num_threads(2)
    manifest = json.loads((OUT / "sequences.json").read_text())
    assert set(manifest) == set(TRAIN) and len({v["encoder"] for v in manifest.values()}) == 1
    data = {m: examples(m, manifest[m]) for m in TRAIN}
    validation = {}
    for m, (x, flags) in data.items():
        model, _ = fit([v[0] for k, v in data.items() if k != m])
        with torch.no_grad():
            z = model(x.flatten(0, 1)).reshape(-1, 4).numpy()
        correct = z[:, :2].sum(1) > z[:, 2:].sum(1)
        validation[m] = {
            k: [int(correct[mask].sum()), int(mask.sum())]
            for k, mask in [
                ("all", np.ones(len(x), bool)),
                ("same", flags[:, 0]),
                ("close_same", flags.all(1)),
            ]
        }
        print(m, validation[m], flush=True)
    model, loss = fit([v[0] for v in data.values()])
    path = OUT / "temporal.pt"
    torch.save(model.state_dict(), path)
    report = {
        "training": manifest,
        "encoder": manifest[TRAIN[0]]["encoder"],
        "sha256": sha(path),
        "seed": 1714,
        "validation": validation,
        "loss": loss,
    }
    (OUT / "training.json").write_text(json.dumps(report, indent=2))
    print(loss)


if __name__ == "__main__":
    main()
