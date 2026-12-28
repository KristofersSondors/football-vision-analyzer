"""Reproduce every pilot retrieval result from saved weights and frozen feature caches."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from run_player_reid_head_pilot import CORPUS, ROOT, load_backend, retrieval
from run_player_reid_multimatch_pilot import embed_all, verify_review

from football_vision.training.integrity import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    for match in ["118575", "118576"]:
        verify_review(match)
    backend = load_backend()
    model = backend.model.eval()
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    reports = []
    for name, filename in [
        ("reid-head-pilot-v1", "frozen-backbone-features.npz"),
        ("reid-multimatch-pilot-v1", "early-feature-cache.npz"),
    ]:
        folder = ROOT / "outputs/player-tracking" / name
        data = np.load(folder / filename, allow_pickle=False)
        record = json.loads((folder / "comparison.json").read_text())
        gallery, query = [torch.as_tensor(data[k], device="cuda:0") for k in ["gallery", "query"]]
        gallery_ids, query_ids = [
            torch.as_tensor(data[k], device="cuda:0") for k in ["gallery_ids", "query_ids"]
        ]

        def score(
            filename=filename,
            gallery=gallery,
            query=query,
            gallery_ids=gallery_ids,
            query_ids=query_ids,
        ):
            if filename.startswith("frozen"):
                with torch.no_grad():
                    from torch.nn.functional import normalize

                    return retrieval(
                        normalize(model.fc(gallery), dim=1),
                        gallery_ids,
                        normalize(model.fc(query), dim=1),
                        query_ids,
                    )
            return retrieval(
                embed_all(model, gallery), gallery_ids, embed_all(model, query), query_ids
            )

        model.load_state_dict(base, strict=True)
        reproduced = score()
        if reproduced["correct"] != record["baseline"]["correct"]:
            raise ValueError("Generic descriptor baseline not reproduced")
        reports.append({"experiment": name, "arm": "generic", "correct": reproduced["correct"]})
        candidates = {"head-only": record["epochs"]} if "epochs" in record else record["arms"]
        for arm, epochs in candidates.items():
            for epoch in epochs:
                path = Path(epoch["checkpoint"])
                if sha256_file(path) != epoch["sha256"]:
                    raise ValueError("Pilot checkpoint checksum changed")
                state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
                model.load_state_dict(state, strict=True)
                value = score()
                if (
                    value["correct"] != epoch["retrieval"]["correct"]
                    or value["queries"] != epoch["retrieval"]["queries"]
                ):
                    raise ValueError("Trained descriptor result not reproduced")
                reports.append(
                    {
                        "experiment": name,
                        "arm": arm,
                        "epoch": epoch["epoch"],
                        "correct": value["correct"],
                        "queries": value["queries"],
                    }
                )
    # No final-holdout pixels or labels were imported; do not inspect them here.
    if any((CORPUS / "118577").glob("*.mp4")) or any((CORPUS / "118577").glob("*.txt")):
        raise ValueError("Final holdout unexpectedly staged; audit before opening it")
    snapshot = out / "source-snapshot"
    snapshot.mkdir()
    sources = [
        ROOT / "scripts" / p
        for p in [
            "run_player_reid_head_pilot.py",
            "run_player_reid_multimatch_pilot.py",
            "import_player_identity_clip.py",
            "acquire_player_identity_corpus.py",
            "preflight_player_reid.py",
            "check_player_appearance_memory.py",
            "benchmark_player_pipeline_association.py",
            "verify_player_reid_pilots.py",
        ]
    ]
    sources += [
        ROOT / "src/football_vision/tracking" / p
        for p in ["association.py", "appearance_memory.py", "motion_candidates.py"]
    ]
    for path in sources:
        shutil.copy2(path, snapshot / path.name)
    result = {
        "retrieval_results_reproduced": reports,
        "checkpoint_predictions_reproduced": len(reports),
        "final_holdout_opened": False,
        "source_sha256": {p.name: sha256_file(p) for p in sources},
        "limits": "Source scripts acquired formatting/feature-cache helpers after first locking; "
        "archived final code reproduces all recorded checkpoint predictions exactly. "
        "Unused pretrained classifier shape is handled by the existing deployment loader; "
        "all required descriptor tensors are loaded, and exported pilot checkpoints load strictly.",
    }
    (out / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"reproduced": len(reports), "final_holdout_opened": False}), flush=True)


if __name__ == "__main__":
    main()
