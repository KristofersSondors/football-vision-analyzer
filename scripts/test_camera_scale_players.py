"""Frozen two-video continuation, only after the two-set validation gate passes."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_runtime_memory import prepare_observations
from evaluate_expanded_players import configuration
from evaluate_hard_player_detector import cohort_metrics, field_filter, locked, pipeline
from expanded_player_detector import ROOT, write
from fit_camera_scale_players import checked
from improve_player_continuity import plan as previous_plan
from improve_player_continuity import source_batches
from prepare_camera_scale_players import OUT

from football_vision.common.schemas import Detection
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file


def prepare():
    checked()
    locked()
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "scripts/evaluate_hard_player_detector.py",
        ROOT / "src/football_vision/evaluation/player_identity.py",
        ROOT / "src/football_vision/detection/postprocess.py",
    ]:
        relative = path.relative_to(ROOT)
        target = OUT / "evaluation-source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "evaluation-plan.json",
        {
            "source_sha256": hashes,
            "parent_plan_sha256": sha256_file(OUT / "locked-plan.json"),
            "fit_plan_sha256": sha256_file(OUT / "fit-plan.json"),
            "previous_evaluation_plan_sha256": sha256_file(
                ROOT / "outputs/player-tracking/focused-player-detector-v1/evaluation-plan.json"
            ),
            "frames": 3000,
            "chunk_frames": 100,
            "raw_floor": 0.1,
            "threshold": 0.35,
            "nms_iou": 0.4,
            "score_policy": "Preserve legacy GPU half-precision RFDETR scores > threshold semantics for high observations, plus unchanged .15<=score<.35 supporting observations. A captured .35009765625 boundary-bin measurement is omitted from the high stream, matching the original direct .35 API. Source scores never altered. The separate opt-in safe adapter is not used here.",
            "limits": "Only validation-passing new weights may run. Same original source timing, field filters, old COCO supporting stream and complete offline tracker. Reproduce both old controls before fitting. No GT into runtime, retuning, source coordinate/score changes, default promotion, or final/new-time reserve access. Both full videos are exposed development data.",
        },
    )


def record():
    p = checked()
    oldp, old = locked()
    entry = json.loads((OUT / "evaluation-plan.json").read_text())
    for path, key in [
        (OUT / "locked-plan.json", "parent_plan_sha256"),
        (OUT / "fit-plan.json", "fit_plan_sha256"),
        (
            ROOT / "outputs/player-tracking/focused-player-detector-v1/evaluation-plan.json",
            "previous_evaluation_plan_sha256",
        ),
    ]:
        if sha256_file(path) != entry[key]:
            raise ValueError("Frozen comparison recipe changed")
    for relative, expected in entry["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Camera comparison implementation changed")
    return p, oldp, old, entry


def controls():
    p, _, old, _ = record()
    results = {}
    for match, expected in old["controls"].items():
        batches, config = source_batches(match, previous_plan(), weak=True)
        output, _ = pipeline(match, batches, config, p, old)
        metrics = evaluate_identities(
            output["complete-pipeline"],
            truth_for(p["sources"][match]["labels"], list(batches)),
            list(batches),
            trackeval_root=ROOT / "outputs/dependencies/TrackEval",
        )
        if metrics != expected["metrics"]:
            raise ValueError(f"Preserved control differs on {match}")
        results[match] = metrics
        print("CAMERA CONTROL REPRODUCED", match, metrics["IDSW"], metrics["CLR_TP"], flush=True)
    write(OUT / "control-replay.json", {"metrics": results, "unchanged_controls_verified": True})


def run_tests():
    p, oldp, old, spec = record()
    selection = json.loads((OUT / "validation-selection.json").read_text())
    candidate = json.loads((OUT / "candidate.json").read_text())
    if (
        selection["candidate"] is None
        or not all(selection["candidate"]["guards"].values())
        or not candidate["crop_guards_passed"]
        or candidate["sha256"] != selection["candidate"]["model"]["sha256"]
    ):
        raise ValueError("No validation-passing candidate; full tests are forbidden")
    if (
        sha256_file(Path(candidate["checkpoint"])) != candidate["sha256"]
        or not json.loads((OUT / "control-replay.json").read_text())["unchanged_controls_verified"]
    ):
        raise ValueError("Frozen new model or control replay missing")
    torch.set_num_threads(4)
    raw = OUT / "raw"
    raw.mkdir(exist_ok=False)
    for match in old["controls"]:
        for kind in ["video", "labels"]:
            if (
                sha256_file(Path(p["sources"][match][kind]))
                != p["sources"][match][kind + "_sha256"]
            ):
                raise ValueError("Full-video development source changed")
        config = configuration(match, candidate=oldp["initial"])
        detector = RFDETRDetector(
            replace(
                config.detector,
                checkpoint_path=candidate["checkpoint"],
                threshold=spec["raw_floor"],
                class_thresholds={0: spec["raw_floor"]},
            )
        )
        folder = raw / match
        folder.mkdir()
        capture = cv2.VideoCapture(p["sources"][match]["video"])
        receipts = []
        try:
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 25:
                raise ValueError("Development video timing changed")
            for start in range(0, spec["frames"], spec["chunk_frames"]):
                path = folder / f"frames-{start:05d}.jsonl"
                with path.open("x", encoding="utf-8") as stream:
                    for frame in range(start, min(start + spec["chunk_frames"], spec["frames"])):
                        ok, pixels = capture.read()
                        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                            raise ValueError("Missing or misaligned development frame")
                        rows = detector.detect(
                            pixels, frame_index=frame, timestamp_seconds=frame / 25
                        )
                        stream.write(
                            json.dumps(
                                {"frame_index": frame, "detections": [r.to_dict() for r in rows]}
                            )
                            + "\n"
                        )
                receipts.append(
                    {
                        "file": path.name,
                        "start": start,
                        "stop": min(start + spec["chunk_frames"], spec["frames"]),
                        "sha256": sha256_file(path),
                    }
                )
                write(folder / f"frames-{start:05d}.json", receipts[-1])
                write(
                    OUT / "status.json",
                    {
                        "status": "testing_new_weights",
                        "source": match,
                        "frames": receipts[-1]["stop"],
                        "total": spec["frames"],
                        "default_changed": False,
                    },
                    exclusive=False,
                )
                print("CAMERA VIDEO", match, receipts[-1]["stop"], flush=True)
        finally:
            capture.release()
        write(
            folder / "manifest.json",
            {
                "chunks": receipts,
                "candidate_sha256": candidate["sha256"],
                "source_video_sha256": p["sources"][match]["video_sha256"],
            },
        )
        del detector
        torch.cuda.empty_cache()
    destination = OUT / "evaluation"
    destination.mkdir(exist_ok=False)
    results = {}
    for match in old["controls"]:
        config = configuration(match, candidate=oldp["initial"])
        field = field_filter(match, config, p, old)
        folder = raw / match
        manifest = json.loads((folder / "manifest.json").read_text())
        batches, removed = {}, 0
        for receipt in manifest["chunks"]:
            path = folder / receipt["file"]
            if sha256_file(path) != receipt["sha256"]:
                raise ValueError("Raw new-model measurements changed")
            for line in path.read_text().splitlines():
                value = json.loads(line)
                frame = value["frame_index"]
                if frame != len(batches):
                    raise ValueError("Noncontiguous development frame coverage")
                rows = [Detection.from_dict(r) for r in value["detections"]]
                if any(float(np.float16(r.confidence)) != r.confidence for r in rows):
                    raise ValueError(
                        "Recorded score dtype differs from declared legacy half semantics"
                    )
                accepted = [
                    r
                    for r in rows
                    if r.confidence < 0.35 or np.float16(r.confidence) > np.float16(0.35)
                ]
                removed += len(rows) - len(accepted)
                batches[frame] = prepare_observations(accepted, config, field_filter=field)
        if len(batches) != 3000:
            raise ValueError("Incomplete two-minute test")
        truth = truth_for(p["sources"][match]["labels"], list(batches))
        arms, audit = pipeline(match, batches, config, p, old)
        results[match] = {}
        for name, rows in arms.items():
            target = destination / match / name
            target.mkdir(parents=True)
            path = target / "predictions.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            if name == "complete-pipeline":
                write(target / "audit.json", audit)
            metrics = evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            control = old["controls"][match]["metrics"]
            precision = metrics["CLR_TP"] / max(1, metrics["CLR_TP"] + metrics["CLR_FP"])
            old_precision = control["CLR_TP"] / (control["CLR_TP"] + control["CLR_FP"])
            guards = {
                "misses_20pct_lower": metrics["CLR_FN"] <= 0.8 * control["CLR_FN"],
                "precision_within_half_point": precision >= old_precision - 0.005,
                "switches_10pct_lower": metrics["IDSW"] <= 0.9 * control["IDSW"],
                "IDF1_nondecreasing": metrics["IDF1"] >= control["IDF1"],
                "HOTA_nondecreasing": metrics["HOTA"] >= control["HOTA"],
            }
            results[match][name] = {
                "metrics": metrics,
                "guards": guards,
                "predictions_sha256": sha256_file(path),
                "geometric_cohorts": cohort_metrics(rows, truth, list(batches)),
                "legacy_high_boundary_measurements_omitted": removed,
                "offline": name == "complete-pipeline",
            }
            print("CAMERA MODEL RESULTS", match, name, json.dumps(metrics), guards, flush=True)
    write(
        destination / "comparison.json",
        {
            "sequences": results,
            "controls": old["controls"],
            "candidate": candidate,
            "default_changed": False,
            "sealed_reserves_opened": False,
            "full_video_selection_used": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "controls", "test"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "controls": controls, "test": run_tests}[args.stage]()
    except Exception as error:
        if OUT.exists():
            write(
                OUT / "status.json",
                {"status": "failed", "error": repr(error), "default_changed": False},
                exclusive=False,
            )
        raise
