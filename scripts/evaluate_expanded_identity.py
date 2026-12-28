"""Long-video full-appearance tracking comparison after detector-crop training."""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import gates
from benchmark_player_runtime_memory import prepare_observations, run_arm
from evaluate_expanded_players import raw_batches
from expanded_player_detector import OUT as CAMPAIGN
from expanded_player_detector import ROOT, write
from expanded_player_detector import plan as detector_plan
from train_detector_crop_identity import OUT as IDENTITY
from train_detector_crop_identity import WEIGHTS

from football_vision.calibration import PitchRegionFilter
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.reid_experiment import DescriptorExperimentTracker
from football_vision.tracking.sportsreid import load_sports_backend

OUT = CAMPAIGN / "identity-runtime"


def prepare():
    from verify_expanded_models import verify

    verify()
    record = detector_plan()
    result = json.loads((IDENTITY / "comparison.json").read_text())
    old = {
        arm: json.loads((CAMPAIGN / "long-evaluation/118575" / arm / "metrics.json").read_text())[
            "metrics"
        ]
        for arm in ["baseline", "trained"]
    }
    detector_choice = (
        "trained" if all(gates(old["baseline"], old["trained"]).values()) else "baseline"
    )
    OUT.mkdir(exist_ok=False)
    models = {"original": {"weights": str(WEIGHTS), "sha256": sha256_file(WEIGHTS)}}
    models.update(
        {
            name: {"weights": v["weights"], "sha256": v["sha256"]}
            for name, v in result["arms"].items()
        }
    )
    sources = {}
    for path in [
        Path(__file__),
        ROOT / "scripts/verify_expanded_models.py",
        ROOT / "src/football_vision/tracking/reid_experiment.py",
        ROOT / "src/football_vision/tracking/boxmot_reid.py",
    ]:
        relative = path.relative_to(ROOT)
        dest = OUT / "source-snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        sources[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "models": models,
            "detector_choice": detector_choice,
            "detector_choice_reason": "All long118575 per-sequence IDF1/HOTA/IDSW/coverage/FP guards, otherwise original detector; prospective132831 has not been opened. Both trained identity models already selected on crop validation before new source.",
            "appearance_threshold": 0.25,
            "source_sha256": sources,
            "sequences": record["long_evaluation"],
            "prefixes": [250, 500],
            "selection": "Compare ByteTrack, same BoT-SORT motion-only, original SportsReID, equal-budget publisher-crop control and detector-crop model on exactly the same real source observations. Trained candidate must satisfy per-sequence nonregression vs ByteTrack AND original appearance control, with >=20% aggregate switch reduction target. No score/box editing, future evidence, fabricated gap positions, or learned fallback. No automatic promotion.",
            "limits": record["limits"],
        },
    )


def plan():
    record = json.loads((OUT / "locked-plan.json").read_text())
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Frozen full-association runtime changed")
    for model in record["models"].values():
        if sha256_file(Path(model["weights"])) != model["sha256"]:
            raise ValueError("Selected identity checkpoint changed")
    return record


def observations(match, record):
    parent = detector_plan()
    raw, config = raw_batches(match, record["detector_choice"], parent)
    capture = cv2.VideoCapture(parent["sources"][match]["video"])
    try:
        field = (
            PitchRegionFilter(
                config.field_filter, width=int(capture.get(3)), height=int(capture.get(4))
            )
            if config.field_filter.enabled
            else None
        )
    finally:
        capture.release()
    return {
        f: prepare_observations(rows, config, field_filter=field) for f, rows in raw.items()
    }, config


def features(record):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    models = {
        name: load_sports_backend(
            weights=Path(spec["weights"]),
            expected_sha256=spec["sha256"],
            dependency_root=ROOT / "outputs/dependencies",
        )
        for name, spec in record["models"].items()
    }
    parent = detector_plan()
    for sequence in record["sequences"]:
        match = sequence["match"]
        batches, _ = observations(match, record)
        folder = target / match
        folder.mkdir()
        total = sum(map(len, batches.values()))
        arrays = {
            name: np.lib.format.open_memmap(
                folder / f"{name}.npy", mode="w+", dtype="float32", shape=(total, 512)
            )
            for name in models
        }
        capture = cv2.VideoCapture(parent["sources"][match]["video"])
        order, offset = [], 0
        try:
            for frame, rows in batches.items():
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Long learned-identity frame alignment failed")
                boxes = np.asarray(
                    [[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in rows], np.float32
                ).reshape(-1, 4)
                order.append(
                    {
                        "frame": frame,
                        "offset": offset,
                        "count": len(rows),
                        "ids": [r.detection_id for r in rows],
                    }
                )
                for name, model in models.items():
                    values = (
                        model.get_features(boxes, image)
                        if len(rows)
                        else np.empty((0, 512), np.float32)
                    )
                    if values.shape != (len(rows), 512) or not np.isfinite(values).all():
                        raise ValueError("Bad externally aligned runtime descriptors")
                    arrays[name][offset : offset + len(rows)] = values
                offset += len(rows)
                if frame % 250 == 0:
                    print("LONG IDENTITY FEATURES", match, frame, "/3000", flush=True)
        finally:
            capture.release()
        write(folder / "row-order.json", order)
        checksums = {}
        for name, array in arrays.items():
            array.flush()
            checksums[name] = sha256_file(folder / f"{name}.npy")
        write(
            folder / "manifest.json",
            {
                "rows": total,
                "features_sha256": checksums,
                "row_order_sha256": sha256_file(folder / "row-order.json"),
                "detector": record["detector_choice"],
            },
        )


def run_model(batches, features, record, name):
    tracker = DescriptorExperimentTracker(
        dependency_root=ROOT / "outputs/dependencies",
        weights=Path(record["models"]["original"]["weights"]),
        with_reid=name != "motion-only",
        appearance_threshold=record["appearance_threshold"],
    )
    result = []
    for frame, rows in batches.items():
        tracked = tracker.update(
            rows,
            frame=None,
            timestamp_seconds=frame / 25,
            embeddings=None if name == "motion-only" else features[frame],
        )
        source = {r.detection_id: r for r in rows}
        identities = [r.track_id for r in tracked if r.track_id is not None]
        if len(identities) != len(set(identities)):
            raise ValueError("One ID assigned to simultaneous people")
        for row in tracked:
            original = source[row.detection_id]
            if (
                row.bbox != original.bbox
                or row.confidence != original.confidence
                or row.timestamp_seconds != original.timestamp_seconds
            ):
                raise ValueError("Identity runtime changed measured source fields")
        result.extend(tracked)
    return result


def evaluate(record):
    target = OUT / "evaluation"
    target.mkdir(exist_ok=False)
    report = {}
    parent = detector_plan()
    for sequence in record["sequences"]:
        match = sequence["match"]
        folder = target / match
        folder.mkdir()
        batches, config = observations(match, record)
        truth = truth_for(parent["sources"][match]["labels"], list(batches))
        feature_folder = OUT / "features" / match
        manifest = json.loads((feature_folder / "manifest.json").read_text())
        order = json.loads((feature_folder / "row-order.json").read_text())
        if sha256_file(feature_folder / "row-order.json") != manifest["row_order_sha256"]:
            raise ValueError("Descriptor source lineage changed")
        rows, _ = run_arm(batches, {}, config, "bytetrack")
        results = {
            "bytetrack": evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
        }
        prefix_receipts = []
        for name in ["motion-only", *record["models"]]:
            vectors = {}
            if name != "motion-only":
                path = feature_folder / f"{name}.npy"
                if sha256_file(path) != manifest["features_sha256"][name]:
                    raise ValueError("Runtime neural vectors changed")
                values = np.load(path, mmap_mode="r")
                for frame_spec in order:
                    frame, offset, count = (
                        frame_spec["frame"],
                        frame_spec["offset"],
                        frame_spec["count"],
                    )
                    if frame_spec["ids"] != [r.detection_id for r in batches[frame]]:
                        raise ValueError("Feature/detection row alignment differs")
                    vectors[frame] = values[offset : offset + count]
            started = time.perf_counter()
            rows = run_model(batches, vectors, record, name)
            metrics = evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            for stop in record["prefixes"]:
                shortened = {f: r for f, r in batches.items() if f < stop}
                replay = run_model(shortened, vectors, record, name)
                if replay != [r for r in rows if r.frame_index < stop]:
                    raise ValueError("Future observations changed already-published IDs")
                prefix_receipts.append({"arm": name, "frames": stop, "exact_prefix": True})
            path = folder / f"{name}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            results[name] = {
                **metrics,
                "association_seconds": time.perf_counter() - started,
                "tracked_sha256": sha256_file(path),
            }
            print("FULL APPEARANCE TRACKING", match, name, json.dumps(metrics), flush=True)
        report[match] = {
            "metrics": results,
            "prefix_checks": prefix_receipts,
            "trained_guards_vs_bytetrack": gates(results["bytetrack"], results["detector-crop"]),
            "trained_guards_vs_original": gates(results["original"], results["detector-crop"]),
        }
    switches = {
        name: sum(v["metrics"][name]["IDSW"] for v in report.values())
        for name in ["bytetrack", "motion-only", *record["models"]]
    }
    write(
        target / "comparison.json",
        {
            "sequences": report,
            "summed_switches": switches,
            "trained_reduction_vs_bytetrack": 1
            - switches["detector-crop"] / max(1, switches["bytetrack"]),
            "default_changed": False,
            "final_reserve_opened": False,
            "limits": record["limits"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "features", "evaluate"])
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else {"features": features, "evaluate": evaluate}[stage](plan())
