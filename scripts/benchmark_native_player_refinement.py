"""Two-view actual-box refinement without new people, with unchanged safety gates."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from benchmark_native_player_details import (
    BASE,
    ROOT,
    config_for,
    proposals,
    truth_for,
    write_json,
)
from benchmark_native_player_details import (
    OUT as FIRST,
)
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm
from inspect_player_detection_errors import match

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.detection.player_box_refinement import refine_player_boxes
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

OUT = BASE / "native-player-refinement-v1"


def combine(raw, details, config, field):
    baseline = prepare_observations(raw, config, field_filter=field)
    accepted, _ = field.partition(details)
    accepted = [replace(d, field_filter_accepted=True) for d in accepted]
    return baseline, refine_player_boxes(baseline, accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "static", "mot"])
    args = parser.parse_args()
    if args.stage == "prepare":
        OUT.mkdir(exist_ok=False)
        original = json.loads((FIRST / "locked-plan.json").read_text())
        sources = original["sources"]
        write_json(
            OUT / "locked-plan.json",
            {
                "sources": sources,
                "hypothesis": "Do not add people. One actual native box can replace an existing "
                "anchor only with >=2 distinct .65-confidence crop views agreeing at .6 IoU, "
                ">=.5 native-anchor IoU, native confidence >=anchor+.05, feet within .35 anchor height, "
                "height/width ratio .5-2, and no two-anchor ambiguity within .15 IoU. "
                "No averaged geometry, black-kit heuristic, GT ID or missing-person inference.",
                "static_guards": original["static_guards"],
                "mot_guards": original["mot_guards"],
                "fresh_if_mot_passes": original["fresh_if_mot_passes"],
                "reuses": {
                    name: sha256_file(FIRST / "static" / name / "native-observations.jsonl")
                    for name in sources
                },
                "source_sha256": {
                    str(p.relative_to(ROOT)): sha256_file(p)
                    for p in [
                        Path(__file__),
                        ROOT / "src/football_vision/detection/player_detail.py",
                        ROOT / "src/football_vision/detection/player_detail_agreement.py",
                        ROOT / "src/football_vision/detection/player_box_refinement.py",
                    ]
                },
                "pretrained_detector_sha256": sha256_file(
                    Path("data/local/models/rf-detr-small.pth")
                ),
                "limits": "Post-audit development hypothesis, not independent confirmation. No neural fitting, "
                "training annotations, ball changes, final reserve or default promotion. Cross-view agreement "
                "is correlated evidence, not a calibrated probability or a role classifier.",
            },
        )
        return
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Source differs from frozen plan")
    if (
        args.stage == "mot"
        and not json.loads((OUT / "static/comparison.json").read_text())["passed"]
    ):
        raise ValueError("Static failure: no dense compute or confirmation")
    folder = OUT / args.stage
    folder.mkdir(exist_ok=False)
    detector = (
        RFDETRDetector(replace(config_for("day").detector, tiled_class_ids=[]))
        if args.stage == "mot"
        else None
    )
    report = {"clips": {}}
    for clip, spec in plan["sources"].items():
        config = config_for(clip)
        destination = folder / clip
        destination.mkdir()
        reuse = FIRST / "static" / clip / "native-observations.jsonl"
        if (
            sha256_file(reuse) != plan["reuses"][clip]
            or sha256_file(Path(spec["raw"])) != spec["raw_sha256"]
        ):
            raise ValueError("Immutable source proposals changed")
        if args.stage == "mot":
            frames = list(range(spec["start"], spec["stop"]))
            raw, details, field, config, cost = proposals(
                clip, spec, frames, detector, destination, reuse=reuse
            )
        else:
            raw = load_batches(Path(spec["raw"]))
            details = {
                int(row["frame_index"]): [Detection.from_dict(d) for d in row["detections"]]
                for line in reuse.read_text().splitlines()
                if (row := json.loads(line))
            }
            frames = sorted(details)
            width, height = (4096, 1080) if clip.startswith("day") else (3840, 1906)
            field = PitchRegionFilter(config.field_filter, width=width, height=height)
            cost = {"fresh_neural_inference": False}
        batches = {name: {} for name in ["baseline", "agreement"]}
        for frame in frames:
            batches["baseline"][frame], batches["agreement"][frame] = combine(
                raw[frame], details[frame], config, field
            )
            if len(batches["agreement"][frame]) != len(batches["baseline"][frame]):
                raise ValueError("Refinement added or removed people")
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for candidate, candidate_batches in batches.items():
            if args.stage == "static":
                counts = {"TP": 0, "FP": 0, "FN": 0}
                for frame in frames:
                    matches = len(match([b for _, b in truth[frame]], candidate_batches[frame]))
                    counts["TP"] += matches
                    counts["FP"] += len(candidate_batches[frame]) - matches
                    counts["FN"] += len(truth[frame]) - matches
                metrics[candidate] = counts
            else:
                for arm in ["bytetrack", "cbiou-small"]:
                    name = f"{candidate}/{arm}"
                    rows, timing = run_arm(candidate_batches, {}, config, arm)
                    (destination / f"{candidate}-{arm}.jsonl").write_text(
                        "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
                    )
                    metrics[name] = evaluate_identities(
                        rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                    )
                    metrics[name]["timing"] = timing
        report["clips"][clip] = {"metrics": metrics, "inference_cost": cost}
        print(clip, metrics, flush=True)
    values = [c["metrics"] for c in report["clips"].values()]
    if args.stage == "static":
        safe = all(
            v["agreement"]["TP"] >= v["baseline"]["TP"]
            and v["agreement"]["FP"] <= 1.05 * v["baseline"]["FP"]
            for v in values
        )
        gain = sum(v["agreement"]["TP"] for v in values) >= 1.01 * sum(
            v["baseline"]["TP"] for v in values
        )
        report.update(passed=safe and gain, safety=safe, meaningful_gain=gain)
    else:
        report["passes"] = {}
        for arm in ["bytetrack", "cbiou-small"]:
            checks = [gates(v[f"baseline/{arm}"], v[f"agreement/{arm}"]) for v in values]
            gain = sum(v[f"agreement/{arm}"]["CLR_TP"] for v in values) >= 1.01 * sum(
                v[f"baseline/{arm}"]["CLR_TP"] for v in values
            )
            report["passes"][arm] = {
                "guards": checks,
                "meaningful_gain": gain,
                "passed": gain and all(all(g.values()) for g in checks),
            }
    report["default_changed"] = False
    write_json(folder / "comparison.json", report)
    print("PASS:", report.get("passed", report.get("passes")), flush=True)


if __name__ == "__main__":
    main()
