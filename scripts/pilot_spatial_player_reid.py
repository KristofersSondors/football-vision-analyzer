"""Four-band spatial control and fixed-final, match-local regional-head training."""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import train_sports_player_identity as previous
from run_player_reid_head_pilot import retrieval, triplet_loss
from torch import nn
from torch.nn import functional as F

from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_reid import SpatialDescriptorHead, spatial_pools
from football_vision.training.player_identity_sampling import sample_identity_moments

ROOT = Path(__file__).resolve().parents[1]
OLD = previous.OUT
OUT = ROOT / "outputs/player-tracking/spatial-player-reid-v1"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    original = previous.checked_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [Path(__file__), ROOT / "src/football_vision/tracking/spatial_reid.py"]:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": original["sources"],
            "weights": original["weights"],
            "weights_sha256": original["weights_sha256"],
            "parent_plan_sha256": sha256_file(OLD / "locked-plan.json"),
            "parent_feature_manifest_sha256": sha256_file(OLD / "features/manifest.json"),
            "source_sha256": hashes,
            "training": original["training"],
            "arms": ["global", "spatial-raw", "spatial-signed", "spatial-trained"],
            "descriptor": "Same frozen SportsReID OSNet-x1.0 feature map. Global signed descriptor plus four ordered adaptive horizontal bands. Half cosine mass global, half equally distributed over L2-normalised bands. Raw arm uses pooled backbone bands. Signed arm applies the original signed FC+BN neck separately to each band. Trained arm adapts four separate band necks only. Uniform crop bands are NOT anatomical masks, visibility estimates or jersey OCR. Inspired by part-pooling literature, not an implementation of trained PCB/PRTreID.",
            "training_scope": "Exact previous 3631 original crops and mirrors, same three train matches and 200 moments. Eight identities and four distinct frames per match-local batch, equal match update counts. Freeze global descriptor, backbone and all BN running statistics. Only four band Linear+BN affine heads and per-match training prototypes learn. Prototype CE scale16 + cosine triplet margin.2 + teacher cosine anchor1. Fixed final epoch4, no intermediate-epoch selection.",
            "selection": "Global control must reproduce 318/660 original sports validation retrieval before training. Among three fixed regional candidates, require macro rank1 >= global+.02 and overall rank1 nondecreasing. Highest macro, tie raw/signed before trained. Retrieval is only a screen. Then .25/.40 BoT-SORT thresholds unchanged: each continuous30s clip IDF1/HOTA nondecreasing, IDSW no worse, TP>=99%, unmatched<=105% vs causal and same-threshold sports; require macroIDF1 +.01 or sumIDSW <=90%. Only then prospective day4000-4749/night3000-3249, never automatic default promotion.",
            "limits": original["limits"]
            + " Three spatial candidates on exposed validation, not a fresh independent test. No new pixels, labels, models or ball pool downloaded. Source row order and measured fields remain fixed.",
        },
    )


def checked_plan():
    previous.checked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(OLD / "locked-plan.json") != plan["parent_plan_sha256"]
        or sha256_file(OLD / "features/manifest.json") != plan["parent_feature_manifest_sha256"]
    ):
        raise ValueError("Parent sources changed")
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Spatial experiment changed after lock")
    return plan


def acquire(plan):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = previous.backend_for(plan)
    old_manifest = json.loads((OLD / "features/manifest.json").read_text())
    manifest = {}
    for name, item in old_manifest.items():
        match, role = name.split("-")
        spec = plan["sources"][match]
        old_path = OLD / "features" / (name + ".npz")
        lineage_path = OLD / "features" / (name + "-lineage.json")
        if (
            sha256_file(old_path) != item["data_sha256"]
            or sha256_file(lineage_path) != item["lineage_sha256"]
        ):
            raise ValueError("Source crop lineage changed")
        lineage = json.loads(lineage_path.read_text())
        with np.load(old_path, allow_pickle=False) as data:
            control = data["values"].copy()
            ids, frames = data["identities"].copy(), data["frames"].copy()
        global_values = np.empty_like(control)
        regions = np.empty((len(control), 4, control.shape[1]), np.float32)
        capture = cv2.VideoCapture(spec["video"])
        times = sorted(set(frames.tolist()))
        maximum = 0.0
        try:
            for count, frame in enumerate(times):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Spatial crop source seek mismatch")
                indices = np.flatnonzero(frames == frame)
                rows = [lineage[i] for i in indices]
                original = [r for r in rows if not r["mirrored"]]
                expected = (
                    original + [{**r, "mirrored": True} for r in original]
                    if role == "train"
                    else original
                )
                if rows != expected:
                    raise ValueError("Source original/mirror row order changed")
                boxes = np.asarray(
                    [
                        [
                            r["bbox_xywh"][0],
                            r["bbox_xywh"][1],
                            r["bbox_xywh"][0] + r["bbox_xywh"][2],
                            r["bbox_xywh"][1] + r["bbox_xywh"][3],
                        ]
                        for r in original
                    ]
                )
                tensor = backend.get_crops(boxes, image)
                if role == "train":
                    tensor = torch.cat([tensor, tensor.flip(3)])
                with torch.inference_mode():
                    g, parts = spatial_pools(backend.model.forward_features(tensor))
                g, parts = g.cpu().numpy(), parts.cpu().numpy()
                error = float(np.max(np.abs(g - control[indices])))
                maximum = max(maximum, error)
                if not np.allclose(g, control[indices], atol=1e-5, rtol=1e-5):
                    raise ValueError(
                        "Spatial extraction no longer reproduces original global pools"
                    )
                global_values[indices], regions[indices] = g, parts
                if count % 30 == 0:
                    print("Spatial source extraction", name, count, "/", len(times), flush=True)
        finally:
            capture.release()
        path = target / (name + ".npz")
        np.savez_compressed(
            path, global_values=global_values, regions=regions, identities=ids, frames=frames
        )
        manifest[name] = {
            **item,
            "data_sha256": sha256_file(path),
            "global_source_max_difference": maximum,
            "lineage": str(lineage_path),
            "source_view_count": len(ids),
        }
    write_json(target / "manifest.json", manifest)


def read_caches():
    manifest = json.loads((OUT / "features/manifest.json").read_text())
    caches = {}
    for name, record in manifest.items():
        path = OUT / "features" / (name + ".npz")
        if (
            sha256_file(path) != record["data_sha256"]
            or sha256_file(Path(record["lineage"])) != record["lineage_sha256"]
        ):
            raise ValueError("Spatial cache changed")
        with np.load(path, allow_pickle=False) as data:
            caches[name] = {k: data[k].copy() for k in data.files}
    return manifest, caches


def fit(plan):
    target = OUT / "training"
    target.mkdir(exist_ok=False)
    settings = plan["training"]
    torch.set_num_threads(4)
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    backend = previous.backend_for(plan)
    head = SpatialDescriptorHead(backend.model.fc).cuda().eval()
    base = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    manifest, caches = read_caches()
    device = torch.device("cuda:0")

    def tensors(data):
        return (
            torch.as_tensor(data["global_values"], device=device),
            torch.as_tensor(data["regions"], device=device),
        )

    gallery, query = tensors(caches["118575-gallery"]), tensors(caches["118575-query"])
    gallery_ids = torch.as_tensor(caches["118575-gallery"]["identities"], device=device)
    query_ids = torch.as_tensor(caches["118575-query"]["identities"], device=device)

    def embed_all(values, mode="signed"):
        with torch.no_grad():
            return torch.cat(
                [
                    head(values[0][i : i + 128], values[1][i : i + 128], mode=mode)
                    for i in range(0, len(values[0]), 128)
                ]
            )

    def evaluate(mode):
        return retrieval(embed_all(gallery, mode), gallery_ids, embed_all(query, mode), query_ids)

    reports = {
        "global": evaluate("global"),
        "spatial-raw": evaluate("raw"),
        "spatial-signed": evaluate("signed"),
    }
    if reports["global"]["correct"] != 318 or reports["global"]["queries"] != 660:
        raise ValueError("Global retrieval control differs from original sports descriptor")
    print("SPATIAL CONTROLS", {k: v["macro_rank1"] for k, v in reports.items()}, flush=True)
    pools, prototypes = {}, nn.ModuleDict()
    for match, spec in plan["sources"].items():
        if spec["split"] != "train":
            continue
        data = caches[match + "-train"]
        ids = sorted(set(data["identities"].tolist()))
        labels = np.asarray([ids.index(i) for i in data["identities"]])
        values = tensors(data)
        teacher = embed_all(values)
        prototype = nn.Linear(teacher.shape[1], len(ids), bias=False).to(device)
        with torch.no_grad():
            prototype.weight.copy_(
                torch.stack(
                    [
                        teacher[torch.as_tensor(labels == i, device=device)].mean(0)
                        for i in range(len(ids))
                    ]
                )
            )
        prototypes[match] = prototype
        pools[match] = {
            "values": values,
            "teacher": teacher,
            "labels": labels,
            "frames": data["frames"],
        }
    parameters = list(head.region_heads.parameters()) + list(prototypes.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    epochs, started = [], time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        for step in range(settings["steps_per_epoch"]):
            match = list(pools)[step % len(pools)]
            pool = pools[match]
            indices, labels = sample_identity_moments(
                pool["labels"],
                pool["frames"],
                rng=rng,
                identities_per_batch=settings["identities_per_batch"],
                views=settings["views"],
            )
            index = torch.as_tensor(indices, device=device)
            labels_t = torch.as_tensor(labels, device=device)
            features = head(pool["values"][0][index], pool["values"][1][index])
            logits = 16 * features @ F.normalize(prototypes[match].weight, dim=1).T
            loss = (
                F.cross_entropy(logits, labels_t)
                + triplet_loss(features, labels_t)
                + (1 - (features * pool["teacher"][index]).sum(1)).mean()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite regional-head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        epochs.append({"epoch": epoch, "mean_loss": float(np.mean(losses))})
        print("REGIONAL TRAINING", epochs[-1], flush=True)
    reports["spatial-trained"] = evaluate("signed")
    state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    changed = [k for k in state if not torch.equal(state[k], base[k])]
    if not changed or any(
        not k.startswith("region_heads.") or "running_" in k or "num_batches_tracked" in k
        for k in changed
    ):
        raise ValueError("Frozen global descriptor or BN statistics changed")
    weights = target / "regional-heads-fixed-final4.pt"
    torch.save(
        {"state_dict": state, "regions": 4, "base_weights_sha256": plan["weights_sha256"]}, weights
    )
    baseline = reports["global"]
    passing = [
        arm
        for arm in plan["arms"]
        if arm != "global"
        and reports[arm]["macro_rank1"] >= baseline["macro_rank1"] + 0.02
        and reports[arm]["rank1"] >= baseline["rank1"]
    ]
    selected = max(
        passing, key=lambda a: (reports[a]["macro_rank1"], -plan["arms"].index(a)), default=None
    )
    write_json(
        OUT / "comparison.json",
        {
            "retrieval": reports,
            "epochs": epochs,
            "selected_for_runtime": selected,
            "weights": str(weights),
            "weights_sha256": sha256_file(weights),
            "updated_tensors": changed,
            "training_seconds": time.perf_counter() - started,
            "training_original_crops": sum(
                v["original_crops"] for k, v in manifest.items() if k.endswith("train")
            ),
            "runtime_changed": False,
            "final_reserve_opened": False,
            "limits": plan["limits"],
        },
    )
    print(
        "REGIONAL RESULT",
        {k: v["macro_rank1"] for k, v in reports.items()},
        "RUNTIME CANDIDATE",
        selected,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "fit"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        {"acquire": acquire, "fit": fit}[stage](checked_plan())
