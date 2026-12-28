"""Fixed precision-focused offline recovery with unmodified high-confidence identities."""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from benchmark_native_player_details import truth_for
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards, source_batches
from improve_player_continuity import plan as parent_plan

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.observed_player_bridges import recover_observed_player_bridges
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

OUT = PARENT / "two-sided-observed-recovery-v1"


def prepare():
    parent = parent_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/observed_player_bridges.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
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
            "source_sha256": hashes,
            "profiles": {
                f"two-sided-{gap}s-floor{floor}": {
                    "maximum_gap_seconds": gap,
                    "minimum_weak_confidence": floor,
                    "minimum_iou": 0.5,
                    "ambiguity_margin": 0.1,
                    "minimum_run": 3,
                }
                for gap in [1.0, 2.0]
                for floor in [0.15, 0.25]
            },
            "linking": asdict(TrackletLinkConfig(**parent["offline_profiles"]["2.0"])),
            "input": "high-default source IDs, then fixed whole-ID 2s linking control. Only actual weak measurements admitted inside two-sided same-ID gaps. Weak measurements never update the strong path. Four fixed profiles, both clips reported.",
            "selection": parent["selection"],
            "limits": "Exploratory follow-up after first-clip unrestricted recovery added unmatched boxes. Locked before second-clip weak results. No truth enters runtime. Strong observations and aliased IDs unchanged; interpolation is only an internal admission gate. Future endpoints used, not live. No deployment or final reserved data access.",
        },
    )


def screen(match):
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]:
        raise ValueError("Parent plan changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Observed recovery changed after lock")
    control_path = PARENT / "high-screen" / match / "high-default.jsonl"
    expected = json.loads((PARENT / "high-screen/comparison.json").read_text())["sequences"][match][
        "high-default"
    ]["tracked_sha256"]
    if sha256_file(control_path) != expected:
        raise ValueError("Strong path changed")
    with control_path.open(encoding="utf-8") as stream:
        strong = [Detection.from_dict(json.loads(line)) for line in stream]
    linked, links = link_player_tracklets(strong, TrackletLinkConfig(**record["linking"]))
    batches, _ = source_batches(match, parent, weak=True)
    weak = [row for rows in batches.values() for row in rows if row.confidence < 0.35]
    truth = truth_for(parent["sources"][match]["labels"], list(batches))
    report = {}
    for name, spec in record["profiles"].items():
        folder = OUT / "screen" / match / name
        folder.mkdir(parents=True, exist_ok=False)
        output, audit = recover_observed_player_bridges(linked, weak, **spec)
        path = folder / "predictions.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in output:
                stream.write(json.dumps(row.to_dict()) + "\n")
        write(folder / "audit.json", {"linking": links, "recovery": audit})
        metrics = evaluate_identities(
            output, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        report[name] = {
            "metrics": metrics,
            "guards": guards(metrics, parent["inputs"][match]["controls"]),
            "predictions_sha256": sha256_file(path),
            "offline_future_observations": True,
            "added_weak_observations": audit["added_actual_weak_observations"],
        }
        print(
            "OBSERVED BRIDGES",
            match,
            name,
            {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
            "added",
            audit["added_actual_weak_observations"],
            flush=True,
        )
    write(
        OUT / "screen" / match / "comparison.json",
        {"sequences": {match: report}, "default_changed": False},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "118575", "132831"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        screen(stage)
