"""Train only a metric projection on frozen SportsReID features. No test sources."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from train_sports_player_identity import backend_for

TRAIN = ("117092", "118576", "128058")
SEED = 1712
ROOT = Path("outputs/player-tracking")
SOURCE = ROOT / "sportsreid-three-match-training-v1"
OUT = ROOT / "football-reid-v12"


def load_training():
    plan = json.loads((SOURCE / "locked-plan.json").read_text())
    manifest = json.loads((SOURCE / "features/manifest.json").read_text())
    model = backend_for(plan).model
    model.eval()
    pools = {}
    info = {}
    for m in TRAIN:
        spec = plan["sources"][m]
        assert spec["split"] == "train"
        key = f"{m}-train"
        record = manifest[key]
        paths = [SOURCE / "features" / f"{key}{suffix}" for suffix in (".npz", "-lineage.json")]
        for p, k in zip(paths, ["data_sha256", "lineage_sha256"]):
            if hashlib.sha256(p.read_bytes()).hexdigest() != record[k]:
                raise ValueError(p)
        with np.load(paths[0]) as data:
            labels = data["identities"]
            frames = data["frames"]
            assert set(frames) <= set(spec["frames"])
            lineage = json.loads(paths[1].read_text())
            assert [(r["publisher_id"], r["frame"]) for r in lineage] == list(zip(labels, frames))
            original = np.array([not r["mirrored"] for r in lineage])
            with torch.no_grad():
                feat = F.normalize(model.fc(torch.from_numpy(data["values"]).cuda())).cpu()
            pools[m] = (feat, labels, frames, original)
            info[m] = dict(record, source_sha256=spec["video_sha256"])
    return pools, info, plan["weights_sha256"]


def fit(pools):
    # Each episode draws six distinct times for each identity within a single match.
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    ids = {}
    for m, (_, labels, frames, _) in pools.items():
        ids[m] = []
        for j in np.unique(labels):
            moments = [
                np.flatnonzero((labels == j) & (frames == t))
                for t in np.unique(frames[labels == j])
            ]
            if len(moments) >= 6:
                ids[m].append(np.stack(moments))
    w = torch.nn.Parameter(torch.eye(512))
    opt = torch.optim.AdamW([w], lr=0.00055, weight_decay=0.002)
    history = []
    for epoch in range(12):
        losses = []
        for _ in range(12):
            for m, (x, _, _, _) in pools.items():
                sample = np.stack(
                    [
                        a[rng.choice(len(a), 6, replace=False), rng.integers(0, a.shape[1], size=6)]
                        for a in ids[m]
                    ]
                )
                batch = x[sample]
                emb = F.normalize(F.linear(F.dropout(batch, p=0.08, training=True), w), dim=-1)
                prototypes = F.normalize(emb[:, :3].mean(1), dim=1)
                queries = emb[:, 3:].flatten(0, 1)
                target = torch.arange(len(sample)).repeat_interleave(3)
                sim = queries @ prototypes.T
                pos = sim.gather(1, target[:, None]).flatten()
                hard = sim.masked_fill(F.one_hot(target, len(sample)).bool(), -2).max(1).values
                anchor = (1 - (emb * batch).sum(-1)).mean()
                loss = (
                    F.cross_entropy(18 * sim, target)
                    + F.relu(0.12 + hard - pos).mean()
                    + 0.45 * anchor
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return w.detach(), history


def retrieval(pool, w):
    x, labels, frames, original = pool
    z = F.normalize(F.linear(x, w))
    split = np.median(np.unique(frames))
    gallery = original & (frames < split)
    query = original & (frames > split)
    ids = np.unique(labels[gallery])
    assert set(labels[query]) <= set(ids)
    centers = F.normalize(torch.stack([z[gallery & (labels == j)].mean(0) for j in ids]))
    correct = ids[(z[query] @ centers.T).argmax(1).numpy()] == labels[query]
    return [int(correct.sum()), len(correct)]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    pools, info, digest = load_training()
    folds = {}
    for hold in TRAIN:
        w, _ = fit({m: p for m, p in pools.items() if m != hold})
        folds[hold] = {
            "base": retrieval(pools[hold], torch.eye(512)),
            "trained": retrieval(pools[hold], w),
        }
        print(hold, folds[hold], flush=True)
    w, losses = fit(pools)
    file = OUT / "football-projection.npy"
    np.save(file, w.numpy())
    report = {
        "seed": SEED,
        "training": info,
        "encoder": digest,
        "validation": folds,
        "loss": losses,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }
    (OUT / "training.json").write_text(json.dumps(report, indent=2))
    print(losses, flush=True)


if __name__ == "__main__":
    main()
