"""Image-derived near-touchline exclusion; a camera-specific, non-GT calibration."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
from benchmark_native_player_details import truth_for
from compare_recovery_motion_methods import replay
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards, run_arm, source_batches
from improve_player_continuity import plan as parent_plan

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.detection.cross_model_players import corroborated_model_recovery
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

OUT = PARENT / "near-touchline-exclusion-v1"


def prepare():
    parent_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/calibration/field_region.py",
        ROOT / "src/football_vision/detection/cross_model_players.py",
        ROOT / "scripts/compare_recovery_motion_methods.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    old_plan = PARENT / "cross-model-observed-recovery-v1/locked-plan.json"
    old = json.loads(old_plan.read_text())
    write(
        OUT / "locked-plan.json",
        {
            "parent_sha256": sha256_file(PARENT / "locked-plan.json"),
            "cross_model_plan_sha256": sha256_file(old_plan),
            "source_sha256": hashes,
            "original_streams": old["original_streams"],
            "reference_image": str(PARENT / "132831-source-frame0.jpg"),
            "reference_image_sha256": sha256_file(PARENT / "132831-source-frame0.jpg"),
            "near_touchline_polygon_132831": [
                [0, 0],
                [1, 0],
                [1, 0.622],
                [0.933, 0.622],
                [0.9, 0.655],
                [0.85, 0.687],
                [0.8, 0.715],
                [0.75, 0.735],
                [0.7, 0.747],
                [0.65, 0.756],
                [0.6, 0.763],
                [0.55, 0.763],
                [0.5, 0.758],
                [0.45, 0.75],
                [0.4, 0.735],
                [0.35, 0.715],
                [0.3, 0.695],
                [0.25, 0.662],
                [0.2, 0.624],
                [0.15, 0.579],
                [0.1, 0.527],
                [0.075, 0.5],
                [0, 0.57],
            ],
            "margin_source_pixels": 24,
            "profiles": {
                "touchline-bytetrack-high": {"cross": False, "cbiou": False},
                "touchline-cbiou-high": {"cross": False, "cbiou": True},
                "touchline-cbiou-cross": {"cross": True, "cbiou": True},
                "touchline-cbiou-cross-instant": {
                    "cross": True,
                    "cbiou": True,
                    "minimum_consecutive_frames": 1,
                },
            },
            "cross_spec": {"original_floor": 0.55, "support_floor": 0.15, "minimum_run": 3},
            "cbiou_spec": old["methods"]["cbiou-recent"],
            "selection": parent_plan()["selection"],
            "limits": "Manual visible near-touchline trace from source frame0 only, before scoring this calibration. No player GT used to choose boundary. Conservative upper region intentionally open: not a complete pitch polygon or automatic calibration. First clip keeps its existing polygon unchanged; second now excludes foreground behind the near touchline. No role classifier. All four profiles both clips reported, including stricter/instant birth control. No trained weights or annotation changes, final reserve access or automatic promotion. Exploratory after weak/cross-model misses; compares against prior no-extra-boundary controls rather than attributing gain solely to ML.",
        },
    )


def screen():
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]
        or sha256_file(Path(record["reference_image"])) != record["reference_image_sha256"]
    ):
        raise ValueError("Touchline reference changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Touchline experiment implementation changed after lock")
    destination = OUT / "screen"
    destination.mkdir(exist_ok=False)
    report = {}
    for match in parent["inputs"]:
        batches, config = source_batches(match, parent, weak=True)
        original = {f: [] for f in batches}
        spec = record["original_streams"][match]
        if sha256_file(Path(spec["path"])) != spec["sha256"]:
            raise ValueError("Original detector cache changed")
        with Path(spec["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = Detection.from_dict(json.loads(line))
                original[row.frame_index].append(row)
        rejected_count = 0
        if match == "132831":
            capture = cv2.VideoCapture(parent["sources"][match]["video"])
            try:
                field = PitchRegionFilter(
                    replace(
                        config.field_filter,
                        enabled=True,
                        strategy="manual",
                        normalized_polygon=record["near_touchline_polygon_132831"],
                        boundary_margin_pixels=record["margin_source_pixels"],
                        include_uncertain=True,
                    ),
                    width=int(capture.get(3)),
                    height=int(capture.get(4)),
                )
            finally:
                capture.release()
            original = {f: field.partition(rows)[0] for f, rows in original.items()}
            filtered = {}
            for frame, rows in batches.items():
                filtered[frame], rejected = field.partition(rows)
                rejected_count += len(rejected)
            batches = filtered
        strong = {f: [r for r in rows if r.confidence >= 0.35] for f, rows in batches.items()}
        support = {f: [r for r in rows if r.confidence < 0.35] for f, rows in batches.items()}
        merged, audit = corroborated_model_recovery(
            strong, support, original, **record["cross_spec"]
        )
        truth = truth_for(parent["sources"][match]["labels"], list(batches))
        report[match] = {}
        for name, arm in record["profiles"].items():
            source = merged if arm["cross"] else strong
            method = json.loads(json.dumps(record["cbiou_spec"])) if arm["cbiou"] else None
            if "minimum_consecutive_frames" in arm:
                method["tracking"]["minimum_consecutive_frames"] = arm["minimum_consecutive_frames"]
            rows = (
                replay(source, config, method)
                if method
                else run_arm(source, {}, config, "bytetrack")[0]
            )
            for stop in [250, 500]:
                short = {f: v for f, v in source.items() if f < stop}
                prefix = (
                    replay(short, config, method)
                    if method
                    else run_arm(short, {}, config, "bytetrack")[0]
                )
                if prefix != [r for r in rows if r.frame_index < stop]:
                    raise ValueError("Touchline tracking depends on future observations")
            folder = destination / match / name
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            write(
                folder / "audit.json",
                {
                    "rejected_by_near_touchline_before_tracking": rejected_count,
                    "cross_model": audit if arm["cross"] else None,
                },
            )
            metrics = evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            report[match][name] = {
                "metrics": metrics,
                "guards": guards(metrics, parent["inputs"][match]["controls"]),
                "predictions_sha256": sha256_file(path),
                "prediction_layout": "folder",
                "offline_future_observations": False,
                "prefixes_verified": [250, 500],
            }
            print(
                "TOUCHLINE CONTROL",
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
