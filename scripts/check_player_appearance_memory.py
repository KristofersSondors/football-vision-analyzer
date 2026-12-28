"""One fixed top-three view-memory control on the existing validation descriptors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from run_player_reid_head_pilot import ROOT, WEIGHTS, load_backend, retrieval
from run_player_reid_multimatch_pilot import embed_all

from football_vision.tracking.appearance_memory import AppearanceMemory
from football_vision.training.integrity import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    pilot = ROOT / "outputs/player-tracking/reid-multimatch-pilot-v1"
    source = json.loads((pilot / "comparison.json").read_text())
    files = {"generic": WEIGHTS}
    for arm, epochs in source["arms"].items():
        best = max(epochs, key=lambda r: r["retrieval"]["macro_rank1"])
        files[arm] = Path(best["checkpoint"])
    plan = {
        "models": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in files.items()},
        "memory": {"capacity": 32, "top_k": 3, "minimum_spacing_seconds": 0.5},
        "source_sha256": sha256_file(pilot / "early-feature-cache.npz"),
        "comparison": "Centroid per identity versus mean top-three stored-view similarity. "
        "Same 22 validation identities, 660 gallery crops, 660 queries, separated in time.",
        "limits": "Validation retrieval only. No ground truth may enter runtime association. "
        "Not tracking accuracy or a new neural training run; no runtime promotion.",
    }
    (out / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    cache = np.load(pilot / "early-feature-cache.npz", allow_pickle=False)
    backend = load_backend()
    model = backend.model.eval()
    generic_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gallery_input, query_input = [
        torch.as_tensor(cache[k], device="cuda:0") for k in ["gallery", "query"]
    ]
    gallery_ids, query_ids = [cache[k] for k in ["gallery_ids", "query_ids"]]
    lineage = json.loads((pilot / "crop-lineage.json").read_text())["gallery"]
    reports = {}
    for name, path in files.items():
        if name == "generic":
            model.load_state_dict(generic_state, strict=True)
        else:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
        gallery, query = embed_all(model, gallery_input), embed_all(model, query_input)
        centroid = retrieval(
            gallery,
            torch.as_tensor(gallery_ids, device="cuda:0"),
            query,
            torch.as_tensor(query_ids, device="cuda:0"),
        )
        bank = AppearanceMemory()
        for i, vector in enumerate(gallery.cpu().numpy()):
            bank.add(
                int(gallery_ids[i]), vector, timestamp_seconds=lineage[i]["frame"] / 25, clean=True
            )
        identities, similarity = bank.similarities(query.cpu().numpy())
        predicted = np.asarray(identities)[similarity.argmax(1)]
        correct = predicted == query_ids
        macro = float(np.mean([correct[query_ids == i].mean() for i in np.unique(query_ids)]))
        reports[name] = {
            "centroid": centroid,
            "view_memory": {
                "rank1": float(correct.mean()),
                "macro_rank1": macro,
                "correct": int(correct.sum()),
                "queries": len(correct),
            },
            "delta_macro_rank1": macro - centroid["macro_rank1"],
        }
        print(name, "centroid", centroid["macro_rank1"], "view-memory", macro, flush=True)
    (out / "comparison.json").write_text(
        json.dumps({"models": reports, "runtime_changed": False}, indent=2)
    )


if __name__ == "__main__":
    main()
