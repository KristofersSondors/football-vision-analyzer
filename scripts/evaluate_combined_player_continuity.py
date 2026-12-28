"""Final fixed composition screen for this iteration, with no automatic promotion."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
from benchmark_native_player_details import truth_for
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards, source_batches
from improve_player_continuity import plan as parent_plan

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.observed_player_bridges import recover_observed_player_bridges
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

BASE = PARENT / "near-touchline-exclusion-v1"
OUT = PARENT / "combined-candidate-v1"


def prepare():
    parent = parent_plan()
    source = BASE / "screen/comparison.json"
    report = json.loads(source.read_text())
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
            "touchline_comparison_sha256": sha256_file(source),
            "touchline_plan_sha256": sha256_file(BASE / "locked-plan.json"),
            "source_sha256": hashes,
            "base_sha256": {
                match: report["sequences"][match]["touchline-cbiou-cross"]["predictions_sha256"]
                for match in parent["inputs"]
            },
            "linking": parent["offline_profiles"]["2.0"],
            "profiles": {
                f"combined-{gap}s-floor{floor}": {
                    "maximum_gap_seconds": gap,
                    "minimum_weak_confidence": floor,
                    "minimum_iou": 0.5,
                    "ambiguity_margin": 0.1,
                    "minimum_run": 3,
                }
                for gap in [1.0, 2.0]
                for floor in [0.25, 0.30]
            },
            "selection": parent["selection"],
            "limits": "Final planned composition trial in this iteration. Both exposed clips, all four profiles and linked-only control reported. Starts from frozen cross-model C-BIoU with new image-only near-touchline exclusion on132831 and existing region on118575. Fixed whole-ID2s links, then actual two-sided weak recovery. Future frames used; no live claim. Weak score floors chosen for precision from prior exploratory results; not an independent test. No new positions, weight changes, final-reserve access, automatic deployment or weakening of parent acceptance gates.",
        },
    )


def screen():
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]
        or sha256_file(BASE / "screen/comparison.json") != record["touchline_comparison_sha256"]
        or sha256_file(BASE / "locked-plan.json") != record["touchline_plan_sha256"]
    ):
        raise ValueError("Composition inputs changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Composition implementation changed after lock")
    region_record = json.loads((BASE / "locked-plan.json").read_text())
    destination = OUT / "screen"
    destination.mkdir(exist_ok=False)
    report = {}
    for match in parent["inputs"]:
        path = BASE / "screen" / match / "touchline-cbiou-cross/predictions.jsonl"
        if sha256_file(path) != record["base_sha256"][match]:
            raise ValueError("Frozen composition source changed")
        with path.open(encoding="utf-8") as stream:
            strong = [Detection.from_dict(json.loads(line)) for line in stream]
        linked, link_audit = link_player_tracklets(strong, TrackletLinkConfig(**record["linking"]))
        batches, config = source_batches(match, parent, weak=True)
        if match == "132831":
            capture = cv2.VideoCapture(parent["sources"][match]["video"])
            try:
                field = PitchRegionFilter(
                    replace(
                        config.field_filter,
                        enabled=True,
                        strategy="manual",
                        normalized_polygon=region_record["near_touchline_polygon_132831"],
                        boundary_margin_pixels=region_record["margin_source_pixels"],
                        include_uncertain=True,
                    ),
                    width=int(capture.get(3)),
                    height=int(capture.get(4)),
                )
            finally:
                capture.release()
            batches = {f: field.partition(rows)[0] for f, rows in batches.items()}
        weak = [r for rows in batches.values() for r in rows if r.confidence < 0.35]
        truth = truth_for(parent["sources"][match]["labels"], list(batches))
        report[match] = {}
        for name, spec in {"combined-linked-control": None, **record["profiles"]}.items():
            output, audit = (
                recover_observed_player_bridges(linked, weak, **spec)
                if spec
                else (linked, {"added_actual_weak_observations": 0})
            )
            folder = destination / match / name
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in output:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            write(folder / "audit.json", {"linking": link_audit, "recovery": audit})
            metrics = evaluate_identities(
                output, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            report[match][name] = {
                "metrics": metrics,
                "guards": guards(metrics, parent["inputs"][match]["controls"]),
                "predictions_sha256": sha256_file(path),
                "offline_future_observations": True,
                "added_actual_weak_observations": audit["added_actual_weak_observations"],
            }
            print(
                "COMBINED CONTINUITY",
                match,
                name,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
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
