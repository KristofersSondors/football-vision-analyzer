"""Fixed cross-checkpoint recovery screen without extra GPU inference or new labels."""

import argparse
import json
import shutil
from pathlib import Path

from benchmark_native_player_details import truth_for
from compare_recovery_motion_methods import replay
from expanded_player_detector import OUT as ORIGINAL
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards, run_arm, source_batches
from improve_player_continuity import plan as parent_plan

from football_vision.common.schemas import Detection
from football_vision.detection.cross_model_players import corroborated_model_recovery
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

OUT = PARENT / "cross-model-observed-recovery-v1"


def prepare():
    parent = parent_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/detection/cross_model_players.py",
        ROOT / "src/football_vision/detection/player_ensemble.py",
        ROOT / "scripts/compare_recovery_motion_methods.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    original = {}
    for match in parent["inputs"]:
        folder = ORIGINAL / "long-evaluation" / match / "baseline"
        metrics = json.loads((folder / "metrics.json").read_text())
        original[match] = {
            "path": str(folder / "tracked.jsonl"),
            "sha256": metrics["tracked_sha256"],
        }
    write(
        OUT / "locked-plan.json",
        {
            "parent_sha256": sha256_file(PARENT / "locked-plan.json"),
            "source_sha256": hashes,
            "original_streams": original,
            "profiles": {
                f"original{a}-support{b}": {
                    "original_floor": a,
                    "support_floor": b,
                    "minimum_run": 3,
                }
                for a in [0.55, 0.7]
                for b in [0.15, 0.25]
            },
            "methods": {
                "bytetrack": None,
                "cbiou-recent": {
                    "method": "cbiou",
                    "tracking": {
                        "minimum_iou_threshold": 0.2,
                        "state_representation": "xcycwh",
                        "lost_track_buffer": 75,
                    },
                    "buffer_first": 0.15,
                    "buffer_second": 0.30,
                    "gated_assignment": True,
                    "recency_cascade": True,
                },
            },
            "selection": parent["selection"],
            "limits": "Exploratory follow-up to first-clip weak false positives. Original pretrained boxes must be strong, overlap an adapted-model weak box >=.5 IoU and have three consecutive qualifying original raw-ID observations. Trained strong boxes never replaced. Original scores, boxes and class IDs preserved. Old IDs are admission evidence only, never transferred. All four input profiles x two trackers x two development clips reported. Causal prefix checks. No retraining, GT input, new footage, final reserve or automatic promotion. Checkpoints share an ancestor; not statistical independence.",
        },
    )


def screen():
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]:
        raise ValueError("Parent protocol changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Cross-model implementation changed after lock")
    destination = OUT / "screen"
    destination.mkdir(exist_ok=False)
    report = {}
    for match in parent["inputs"]:
        batches, config = source_batches(match, parent, weak=True)
        strong = {f: [r for r in rows if r.confidence >= 0.35] for f, rows in batches.items()}
        support = {f: [r for r in rows if r.confidence < 0.35] for f, rows in batches.items()}
        old_source = record["original_streams"][match]
        if sha256_file(Path(old_source["path"])) != old_source["sha256"]:
            raise ValueError("Original-model source stream changed")
        original = {f: [] for f in batches}
        with Path(old_source["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = Detection.from_dict(json.loads(line))
                original[row.frame_index].append(row)
        truth = truth_for(parent["sources"][match]["labels"], list(batches))
        report[match] = {}
        for profile, spec in record["profiles"].items():
            merged, audit = corroborated_model_recovery(strong, support, original, **spec)
            for method, method_spec in record["methods"].items():
                name = f"{profile}-{method}"
                rows = (
                    run_arm(merged, {}, config, "bytetrack")[0]
                    if method_spec is None
                    else replay(merged, config, method_spec)
                )
                for stop in [250, 500]:
                    short_sources = [
                        {f: rows for f, rows in source.items() if f < stop}
                        for source in [strong, support, original]
                    ]
                    short, _ = corroborated_model_recovery(*short_sources, **spec)
                    prefix = (
                        run_arm(short, {}, config, "bytetrack")[0]
                        if method_spec is None
                        else replay(short, config, method_spec)
                    )
                    if prefix != [r for r in rows if r.frame_index < stop]:
                        raise ValueError("Cross-model recovery consumes future observations")
                folder = destination / match / name
                folder.mkdir(parents=True)
                path = folder / "predictions.jsonl"
                with path.open("x", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row.to_dict()) + "\n")
                write(folder / "audit.json", audit)
                metrics = evaluate_identities(
                    rows,
                    truth,
                    list(batches),
                    trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                )
                report[match][name] = {
                    "metrics": metrics,
                    "guards": guards(metrics, parent["inputs"][match]["controls"]),
                    "predictions_sha256": sha256_file(path),
                    "offline_future_observations": False,
                    "prediction_layout": "folder",
                    "prefixes_verified": [250, 500],
                    "added_actual_observations": audit["added_actual_observations"],
                }
                print(
                    "CROSS MODEL",
                    match,
                    name,
                    {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                    "added",
                    audit["added_actual_observations"],
                    flush=True,
                )
    write(destination / "comparison.json", {"sequences": report, "default_changed": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        screen()
