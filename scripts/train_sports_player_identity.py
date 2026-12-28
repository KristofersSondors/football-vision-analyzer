"""Fixed-final signed SportsReID head adaptation on three training matches."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from run_player_reid_head_pilot import pool_features, retrieval, triplet_loss
from torch import nn
from torch.nn import functional as F

from football_vision.pipeline import sha256_file
from football_vision.tracking.sportsreid import load_sports_backend
from football_vision.training.player_identity_sampling import sample_identity_moments

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/sportsreid-three-match-training-v1"
CORPUS = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
EXTRA = CORPUS.parent / "soccertrack-extra-training-v1/128058"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x1_0_sportsreid.pt"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def reviewed_source(folder):
    manifest = folder / "alignment/manifest.json"
    record = json.loads(manifest.read_text())
    review = json.loads((folder / "alignment/visual-review.json").read_text())
    if review["source_manifest_sha256"] != sha256_file(manifest):
        raise ValueError("Source alignment changed since visual spot-check")
    for kind in ["video", "labels"]:
        if sha256_file(Path(record[kind])) != record[kind + "_sha256"]:
            raise ValueError("Reviewed source bytes changed")
    return {k: record[k] for k in ["video", "labels", "video_sha256", "labels_sha256"]}


def prepare():
    OUT.mkdir(exist_ok=False)
    night = {
        "video": "data/local/117092.mp4",
        "labels": str(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"),
    }
    imported = json.loads((Path(night["labels"]).parent / "import-manifest.json").read_text())
    for kind in ["video", "labels"]:
        night[kind + "_sha256"] = sha256_file(Path(night[kind]))
        if night[kind + "_sha256"] != imported[kind + "_sha256"]:
            raise ValueError("Night import changed")
    sparse = list(range(1000, 1500, 25)) + list(range(3500, 4000, 25))
    sources = {
        "117092": {**night, "split": "train", "frames": sparse},
        "118576": {**reviewed_source(CORPUS / "118576"), "split": "train", "frames": sparse},
        "128058": {**reviewed_source(EXTRA), "split": "train", "frames": list(range(0, 5981, 50))},
        "118575": {**reviewed_source(CORPUS / "118575"), "split": "validation"},
    }
    files = [
        Path(__file__),
        ROOT / "scripts/run_player_reid_head_pilot.py",
        ROOT / "src/football_vision/training/player_identity_sampling.py",
        ROOT / "src/football_vision/tracking/sportsreid.py",
    ]
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": sources,
            "weights": str(WEIGHTS),
            "weights_sha256": sha256_file(WEIGHTS),
            "gallery_frames": list(range(0, 1500, 50)),
            "query_frames": list(range(4500, 6000, 50)),
            "training": {
                "epochs": 4,
                "steps_per_epoch": 120,
                "lr": 0.00003,
                "weight_decay": 0.0001,
                "seed": 10828,
                "identities_per_batch": 8,
                "views": 4,
            },
            "scope": "Only signed Linear+BN descriptor FC parameters; spatial backbone and all BN running statistics frozen. Original/mirror training views, clean publisher crops height>=28,width>=6,other-player IoA<=.25. Four different source moments per identity. Round-robin equal match updates with match-local prototype CE16, cosine triplet margin.2 and teacher-cosine anchor1. No cross-match identity negatives or fake real-person uniqueness.",
            "selection": "Only fixed final epoch4 considered. Require validation macro rank1 >= original sports +.02 and overall rank1 nondecreasing before runtime follow-up. No intermediate-epoch selection. Retrieval alone cannot promote a tracker. Runtime must then pass per-clip IDF1/HOTA/IDSW nonregression, TP99/FP105 vs causal on both continuous30s blocks, and same-threshold sports control, plus1pp macro or10% switch improvement; then prospective time checks. .25/.40 association gates remain unchanged.",
            "source_sha256": hashes,
            "final118577_accessed": False,
            "limits": "Three publisher training match IDs, one heavily exposed validation match; not unseen-game or person-disjoint proof. Research-only optional AGPL runtime and public sports weights; deployment permission requires separate review. No ball training, user label/split mutation or automatic default change. Additional match remains isolated training source.",
        },
    )


def checked_plan():
    record = json.loads((OUT / "locked-plan.json").read_text())
    for path, expected in record["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Training code changed after lock")
    if sha256_file(WEIGHTS) != record["weights_sha256"]:
        raise ValueError("Teacher checkpoint changed")
    for spec in record["sources"].values():
        for kind in ["video", "labels"]:
            if sha256_file(Path(spec[kind])) != spec[kind + "_sha256"]:
                raise ValueError("Training/validation source changed")
    return record


def backend_for(record):
    return load_sports_backend(
        weights=WEIGHTS,
        expected_sha256=record["weights_sha256"],
        dependency_root=ROOT / "outputs/dependencies",
    )


def acquire(record):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = backend_for(record)
    counts = {}
    for match, spec in record["sources"].items():
        arms = (
            [("train", spec["frames"], True, True)]
            if spec["split"] == "train"
            else [
                ("gallery", record["gallery_frames"], False, False),
                ("query", record["query_frames"], False, False),
            ]
        )
        for role, frames, clean, flip in arms:
            values, identities, lineage = pool_features(
                backend, Path(spec["video"]), Path(spec["labels"]), frames, clean=clean, flip=flip
            )
            filename = f"{match}-{role}"
            np.savez_compressed(
                target / (filename + ".npz"),
                values=values,
                identities=identities,
                frames=np.asarray([r["frame"] for r in lineage]),
            )
            write_json(target / (filename + "-lineage.json"), lineage)
            counts[filename] = {
                "views": len(values),
                "original_crops": len(values) // (2 if flip else 1),
                "identities": len(set(identities.tolist())),
                "data_sha256": sha256_file(target / (filename + ".npz")),
                "lineage_sha256": sha256_file(target / (filename + "-lineage.json")),
            }
    write_json(target / "manifest.json", counts)


def train(record):
    result = OUT / "training"
    result.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    settings = record["training"]
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    backend = backend_for(record)
    model = backend.model.eval()
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("fc."))
    device = torch.device("cuda:0")
    manifest = json.loads((OUT / "features/manifest.json").read_text())
    caches = {}
    for key, item in manifest.items():
        path = OUT / "features" / (key + ".npz")
        if sha256_file(path) != item["data_sha256"]:
            raise ValueError("Feature cache changed")
        with np.load(path, allow_pickle=False) as data:
            caches[key] = {k: data[k].copy() for k in data.files}

    def embed(values):
        return F.normalize(model.fc(values), dim=1)

    def all_embeddings(values):
        with torch.no_grad():
            return torch.cat([embed(values[i : i + 256]) for i in range(0, len(values), 256)])

    gallery = torch.as_tensor(caches["118575-gallery"]["values"], device=device)
    query = torch.as_tensor(caches["118575-query"]["values"], device=device)
    gallery_ids = torch.as_tensor(caches["118575-gallery"]["identities"], device=device)
    query_ids = torch.as_tensor(caches["118575-query"]["identities"], device=device)
    baseline = retrieval(all_embeddings(gallery), gallery_ids, all_embeddings(query), query_ids)
    pools, heads = {}, nn.ModuleDict()
    for match, spec in record["sources"].items():
        if spec["split"] != "train":
            continue
        data = caches[match + "-train"]
        ids = sorted(set(data["identities"].tolist()))
        targets = np.asarray([ids.index(i) for i in data["identities"]])
        values = torch.as_tensor(data["values"], device=device)
        teacher = all_embeddings(values)
        head = nn.Linear(512, len(ids), bias=False).to(device)
        with torch.no_grad():
            head.weight.copy_(
                torch.stack(
                    [
                        teacher[torch.as_tensor(targets == i, device=device)].mean(0)
                        for i in range(len(ids))
                    ]
                )
            )
        heads[match] = head
        pools[match] = {
            "values": values,
            "teacher": teacher,
            "ids": targets,
            "frames": data["frames"],
        }
    parameters = list(model.fc.parameters()) + list(heads.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    started = time.perf_counter()
    epochs = []
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        for step in range(settings["steps_per_epoch"]):
            match = list(pools)[step % len(pools)]
            pool = pools[match]
            selected, labels = sample_identity_moments(
                pool["ids"],
                pool["frames"],
                rng=rng,
                identities_per_batch=settings["identities_per_batch"],
                views=settings["views"],
            )
            index, target = (
                torch.as_tensor(selected, device=device),
                torch.as_tensor(labels, device=device),
            )
            features = embed(pool["values"][index])
            logits = 16 * features @ F.normalize(heads[match].weight, dim=1).T
            loss = (
                F.cross_entropy(logits, target)
                + triplet_loss(features, target)
                + (1 - (features * pool["teacher"][index]).sum(1)).mean()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        epochs.append({"epoch": epoch, "mean_loss": float(np.mean(losses))})
        print("Identity training", epochs[-1], flush=True)
    final = retrieval(all_embeddings(gallery), gallery_ids, all_embeddings(query), query_ids)
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith("classifier.")
    }
    changed = [k for k, value in state.items() if not torch.equal(value, base[k])]
    if not changed or any(
        not k.startswith("fc.") or "running_" in k or "num_batches_tracked" in k for k in changed
    ):
        raise ValueError("Frozen backbone/BN training contract violated")
    weights = result / "osnet_x1_0_football-final4.pt"
    torch.save(
        {"state_dict": state, "model_name": "osnet_x1_0", "num_classes": 1, "preprocess": "resize"},
        weights,
    )
    passed = (
        final["macro_rank1"] >= baseline["macro_rank1"] + 0.02
        and final["rank1"] >= baseline["rank1"]
    )
    write_json(
        OUT / "comparison.json",
        {
            "baseline": baseline,
            "fixed_final_epoch4": final,
            "epochs": epochs,
            "weights": str(weights),
            "weights_sha256": sha256_file(weights),
            "updated_tensors": changed,
            "eligible_for_runtime_followup": passed,
            "training_seconds": time.perf_counter() - started,
            "train_original_crops": sum(
                v["original_crops"] for k, v in manifest.items() if k.endswith("train")
            ),
            "train_match_qualified_identities": sum(
                v["identities"] for k, v in manifest.items() if k.endswith("train")
            ),
            "runtime_changed": False,
            "final_reserve_opened": False,
            "limits": record["limits"],
        },
    )
    print(
        json.dumps(
            {
                "sports_macro_rank1": baseline["macro_rank1"],
                "trained_macro_rank1": final["macro_rank1"],
                "runtime_followup": passed,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "train"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        {"acquire": acquire, "train": train}[stage](checked_plan())
