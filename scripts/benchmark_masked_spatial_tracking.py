"""Predicted-box-only masked spatial bank, compared with its same-bank global control."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import benchmark_spatial_player_tracking as features
import diagnose_spatial_player_visibility as visibility
import numpy as np
import pilot_spatial_player_reid as pilot
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates
from benchmark_sportsreid_players import check_plan as sports_plan

from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bytetrack_contrastive import ContrastiveGateConfig
from football_vision.tracking.bytetrack_spatial import SpatialByteTrack

ROOT = pilot.ROOT
OUT = visibility.OUT / "runtime"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    parent = pilot.checked_plan()
    result = json.loads((visibility.OUT / "comparison.json").read_text())
    if result["selected_for_runtime_protocol"] != "trained-masked":
        raise ValueError("Only the selected masked regional model may enter this runtime protocol")
    original = sports_plan()
    training = json.loads((pilot.OUT / "comparison.json").read_text())
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "scripts/benchmark_spatial_player_tracking.py",
        ROOT / "src/football_vision/tracking/bytetrack_spatial.py",
        ROOT / "src/football_vision/tracking/spatial_reid.py",
        ROOT / "src/football_vision/tracking/spatial_visibility.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": original["sources"],
            "inputs": original["inputs"],
            "controls": original["controls"],
            "selected_descriptor": "spatial-trained",
            "regional_checkpoint": training["weights"],
            "regional_checkpoint_sha256": training["weights_sha256"],
            "visibility_result_sha256": sha256_file(visibility.OUT / "comparison.json"),
            "arms": {
                f"{encoder}-{mode}": {
                    "spatial": encoder == "masked",
                    "gate": asdict(ContrastiveGateConfig(mode=mode)),
                }
                for encoder in ["global", "masked"]
                for mode in ["veto", "rank"]
            },
            "source_sha256": hashes,
            "hypothesis": "Do not insert a new BoT-SORT global descriptor after the original regional retrieval gate failed. New masked-distance runtime protocol after separate masked retrieval passed. Preserve causal ByteTrack geometry/lifecycle and measured coordinates. Both controls and candidates collect the same predicted identities and per-band quality hints, max8 spaced views in2s. Three distinct source moments per reference band. Compare global-only similarity with mutually-clear spatial similarity. Penalise already-feasible weak competing edges only, same original veto/rank settings. No labelled identity or GT visibility enters runtime banks.",
            "selection": "Each clip IDF1/HOTA nondecreasing, IDSW no worse, TP>=99%, unmatched<=105% vs causal AND same-mode global-bank control. Actual edge modifications required, plus macroIDF1 +.01 or sumIDSW<=90% vs causal. Highest macro passing, tie veto. Then prospective day4000-4749/night3000-3249 before any recommendation. No automatic selected-default change.",
            "fresh_if_passes": original["fresh_if_passes"],
            "limits": parent["limits"]
            + " Uniform bands with predicted rectangle-overlap hints, not anatomical visibility, OCR or full PRTreID. Predicted banks may be contaminated. Explicitly cache native-image model features; no neural inference inside association.",
        },
    )


def checked_plan():
    parent = pilot.checked_plan()
    sports_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(visibility.OUT / "comparison.json") != plan["visibility_result_sha256"]
        or sha256_file(Path(plan["regional_checkpoint"])) != plan["regional_checkpoint_sha256"]
    ):
        raise ValueError("Masked selection or weights changed")
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Masked runtime code changed after lock")
    return parent, plan


def run_arm(name, spec, batches, encoded, settings):
    tracker = SpatialByteTrack(
        load_config(ROOT / spec["config"]).tracking,
        frame_rate=25,
        image_size=(3840, 1906) if name.startswith("night") else (4096, 1080),
        gate=ContrastiveGateConfig(**settings["gate"]),
        spatial=settings["spatial"],
    )
    output = []
    for frame, batch in batches.items():
        rows = tracker.update(batch, timestamp_seconds=frame / 25, embeddings=encoded[frame])
        measured = {d.detection_id: d for d in batch}
        if any(
            replace(d, track_id=measured[d.detection_id].track_id) != measured[d.detection_id]
            for d in rows
        ):
            raise ValueError("Masked runtime changed a measured field")
        output.extend(rows)
    return output, {
        "modified_edges": tracker.modified_edges,
        "visual_pairs": tracker.visual_pairs,
        "bank_updates": tracker.bank_updates,
    }


def screen(parent, plan):
    features.OUT = (
        OUT  # Explicitly reuse unchanged feature acquisition in this new isolated destination.
    )
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    causal = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = features.input_batches(plan, name)
        encoded = features.features_for(name, batches)
        off, _ = run_arm(
            name,
            spec,
            batches,
            encoded,
            {"spatial": True, "gate": asdict(ContrastiveGateConfig(mode="off"))},
        )
        if off != read_rows(Path(plan["inputs"][name]["forward"]["path"])):
            raise ValueError("Off masked gate failed exact full-source ByteTrack parity")
        predictions, audits = {}, {}
        for arm, settings in plan["arms"].items():
            predictions[arm], audits[arm] = run_arm(name, spec, batches, encoded, settings)
            (folder / (arm + ".jsonl")).write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in predictions[arm])
            )
            write_json(folder / (arm + "-audit.json"), audits[arm])
        frames = list(batches)
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, rows in predictions.items():
            value = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value.update(guards_vs_causal=gates(causal["clips"][name]["0"], value), **audits[arm])
            metrics[arm] = value
            print(
                "MASKED SPATIAL TRACKING",
                name,
                arm,
                {
                    k: value[k]
                    for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP", "modified_edges"]
                },
                flush=True,
            )
        for mode in ["veto", "rank"]:
            metrics["masked-" + mode]["guards_vs_global"] = gates(
                metrics["global-" + mode], metrics["masked-" + mode]
            )
        report["clips"][name] = metrics
    passing, aggregate = [], {}
    for arm in plan["arms"]:
        values = [r[arm] for r in report["clips"].values()]
        aggregate[arm] = {
            "macro_IDF1": float(np.mean([v["IDF1"] for v in values])),
            "sum_IDSW": sum(v["IDSW"] for v in values),
        }
        safe = all(
            all(v["guards_vs_causal"].values()) and all(v.get("guards_vs_global", {}).values())
            for v in values
        )
        meaningful = (
            aggregate[arm]["macro_IDF1"] >= causal["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * causal["aggregate"]["0"]["sum_IDSW"]
        )
        if (
            arm.startswith("masked")
            and safe
            and meaningful
            and sum(v["modified_edges"] for v in values) > 0
        ):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing, key=lambda a: (aggregate[a]["macro_IDF1"], a.endswith("veto")), default=None
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("MASKED CANDIDATE FOR FRESH TIME", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        parent, plan = checked_plan()
        if stage == "acquire":
            features.OUT = OUT
            features.acquire(parent, plan)
        else:
            screen(parent, plan)
