"""Exploratory completion check for source boxes hidden by birth confirmation."""

import argparse
import json
import shutil
from pathlib import Path

from benchmark_native_player_details import truth_for
from evaluate_expanded_players import configuration
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards
from improve_player_continuity import plan as parent_plan

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import reverse_player_tracks
from football_vision.tracking.confirmed_player_births import confirm_player_births

BASE = PARENT / "combined-candidate-v1"
OUT = PARENT / "confirmed-births-v1"


def prepare():
    parent = parent_plan()
    comparison = json.loads((BASE / "screen/comparison.json").read_text())
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/confirmed_player_births.py",
        ROOT / "src/football_vision/tracking/bidirectional.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "parent_sha256": sha256_file(PARENT / "locked-plan.json"),
            "composition_sha256": sha256_file(BASE / "screen/comparison.json"),
            "source_sha256": hashes,
            "base_profile": "combined-1.0s-floor0.3",
            "base_sha256": {
                match: comparison["sequences"][match]["combined-1.0s-floor0.3"][
                    "predictions_sha256"
                ]
                for match in parent["inputs"]
            },
            "profiles": {
                f"confirmed-birth-floor{floor}": {
                    "minimum_confidence": floor,
                    "maximum_backfill_frames": 3,
                }
                for floor in [0.35, 0.55, 0.7]
            },
            "selection": parent["selection"],
            "limits": "Unplanned exploratory lifecycle follow-up after composition narrowly failed second-clip coverage. Evaluation-only inspection found470 and130 unassigned actual boxes near unmatched GT players, respectively; no GT supplied to runtime. Three consecutive existing strong forward observations must agree with the candidate in reverse identity and short motion. Only existing None IDs changed, no new positions/scores/observations. Full reverse pass uses future frames. All three floors both clips reported. Frozen promotion gates remain unchanged; no final/new-time reserve opened or automatic deployment.",
        },
    )


def screen():
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]
        or sha256_file(BASE / "screen/comparison.json") != record["composition_sha256"]
    ):
        raise ValueError("Confirmed birth inputs changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Birth completion changed after lock")
    destination = OUT / "screen"
    destination.mkdir(exist_ok=False)
    report = {}
    for match in parent["inputs"]:
        path = BASE / "screen" / match / record["base_profile"] / "predictions.jsonl"
        if sha256_file(path) != record["base_sha256"][match]:
            raise ValueError("Birth source changed")
        with path.open(encoding="utf-8") as stream:
            forward = [Detection.from_dict(json.loads(line)) for line in stream]
        config = configuration(match, candidate=parent["candidate"])
        frames = list(range(parent["frames"]))
        backward = reverse_player_tracks(forward, config.tracking, frame_rate=25, frames=frames)
        truth = truth_for(parent["sources"][match]["labels"], frames)
        report[match] = {}
        for name, spec in record["profiles"].items():
            output, audit = confirm_player_births(forward, backward, **spec)
            folder = destination / match / name
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in output:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            write(folder / "audit.json", audit)
            metrics = evaluate_identities(
                output, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            report[match][name] = {
                "metrics": metrics,
                "guards": guards(metrics, parent["inputs"][match]["controls"]),
                "predictions_sha256": sha256_file(path),
                "offline_future_observations": True,
                "restored_actual_observations": audit["restored_actual_observations"],
            }
            print(
                "CONFIRMED BIRTHS",
                match,
                name,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                "restored",
                audit["restored_actual_observations"],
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
