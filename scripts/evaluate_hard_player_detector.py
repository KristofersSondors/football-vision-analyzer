"""Frozen two-video test of newly trained weights with the previous tracker unchanged."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_runtime_memory import prepare_observations, run_arm
from compare_recovery_motion_methods import replay
from evaluate_expanded_players import configuration
from expanded_player_detector import ROOT, write
from fit_hard_player_detector import checked
from improve_player_continuity import OUT as PREVIOUS
from improve_player_continuity import plan as previous_plan
from improve_player_continuity import source_batches
from prepare_hard_player_detector import OUT, plan
from scipy.optimize import linear_sum_assignment

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.detection.cross_model_players import corroborated_model_recovery
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import box_iou_matrix, evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import reverse_player_tracks
from football_vision.tracking.confirmed_player_births import confirm_player_births
from football_vision.tracking.observed_player_bridges import recover_observed_player_bridges
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets


def prepare():
    p = plan()
    previous_plan()
    reference = PREVIOUS / "verification.json"
    old = json.loads(reference.read_text())
    region = PREVIOUS / "near-touchline-exclusion-v1/locked-plan.json"
    linking = PREVIOUS / "combined-candidate-v1/locked-plan.json"
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/motion_candidates.py",
        ROOT / "src/football_vision/tracking/association.py",
        ROOT / "src/football_vision/tracking/bytetrack.py",
        ROOT / "src/football_vision/detection/cross_model_players.py",
        ROOT / "src/football_vision/tracking/confirmed_player_births.py",
        ROOT / "src/football_vision/tracking/observed_player_bridges.py",
        ROOT / "src/football_vision/tracking/bidirectional.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
        ROOT / "src/football_vision/detection/rfdetr.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "evaluation-source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "evaluation-plan.json",
        {
            "parent_sha256": sha256_file(OUT / "locked-plan.json"),
            "source_sha256": hashes,
            "previous_verification_sha256": sha256_file(reference),
            "region_plan_sha256": sha256_file(region),
            "link_plan_sha256": sha256_file(linking),
            "controls": old["arms"]["confirmed-birth-floor0.35"],
            "region": json.loads(region.read_text()),
            "linking": json.loads(linking.read_text())["linking"],
            "frames": 3000,
            "chunk_frames": 100,
            "raw_floor": 0.15,
            "primary_operating_point": 0.35,
            "secondary_operating_point": "crop-validation selected threshold if different; same frozen tracker thresholds. Mid scores>=.35 below the selected detector point are not emitted; .15-.35 still provide the unchanged supporting evidence/strict bridge source.",
            "milestone": p["milestone"],
            "limits": "Reproduce previous complete candidate metrics before new inference. Same2x3/896 detector views, NMS.4, camera polygons, old COCO corroborating stream and fixed tracking/postprocessing. No GT into runtime, no threshold or tracker selection on these sequences. Publish all fixed operating arms, not only wins. Original/previous controls retained. Both videos are development data; final and new-time reserves remain sealed. No automatic default changes.",
        },
    )


def locked():
    p = plan()
    record = json.loads((OUT / "evaluation-plan.json").read_text())
    if sha256_file(OUT / "locked-plan.json") != record["parent_sha256"]:
        raise ValueError("Evaluation data recipe changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Fixed evaluator changed after declaration")
    for path, key in [
        (PREVIOUS / "verification.json", "previous_verification_sha256"),
        (PREVIOUS / "near-touchline-exclusion-v1/locked-plan.json", "region_plan_sha256"),
        (PREVIOUS / "combined-candidate-v1/locked-plan.json", "link_plan_sha256"),
    ]:
        if sha256_file(path) != record[key]:
            raise ValueError("Previous controls or calibration changed")
    return p, record


def field_filter(match, config, p, record):
    c = config.field_filter
    if match == "132831":
        region = record["region"]
        c = replace(
            c,
            enabled=True,
            strategy="manual",
            normalized_polygon=region["near_touchline_polygon_132831"],
            boundary_margin_pixels=region["margin_source_pixels"],
            include_uncertain=True,
        )
    capture = cv2.VideoCapture(p["sources"][match]["video"])
    try:
        return PitchRegionFilter(c, width=int(capture.get(3)), height=int(capture.get(4)))
    finally:
        capture.release()


def original_stream(match, frames, field, record):
    spec = record["region"]["original_streams"][match]
    if sha256_file(Path(spec["path"])) != spec["sha256"]:
        raise ValueError("Old COCO supporting measurements changed")
    batches = {f: [] for f in frames}
    with Path(spec["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = Detection.from_dict(json.loads(line))
            batches[row.frame_index].append(row)
    return {f: field.partition(rows)[0] for f, rows in batches.items()}


def pipeline(match, batches, config, p, record, *, threshold=0.35):
    field = field_filter(match, config, p, record)
    batches = {f: field.partition(rows)[0] for f, rows in batches.items()}
    strong = {f: [r for r in rows if r.confidence >= threshold] for f, rows in batches.items()}
    support = {f: [r for r in rows if 0.15 <= r.confidence < 0.35] for f, rows in batches.items()}
    original = original_stream(match, list(batches), field, record)
    merged, audit = corroborated_model_recovery(
        strong, support, original, **record["region"]["cross_spec"]
    )
    causal = replay(merged, config, record["region"]["cbiou_spec"])
    linked, links = link_player_tracklets(causal, TrackletLinkConfig(**record["linking"]))
    weak = [row for rows in support.values() for row in rows]
    recovered, recovery = recover_observed_player_bridges(
        linked,
        weak,
        maximum_gap_seconds=1.0,
        minimum_weak_confidence=0.3,
        minimum_iou=0.5,
        ambiguity_margin=0.1,
        minimum_run=3,
    )
    backward = reverse_player_tracks(
        recovered, config.tracking, frame_rate=25, frames=list(batches)
    )
    output, births = confirm_player_births(
        recovered, backward, minimum_confidence=0.35, maximum_backfill_frames=3
    )
    single = run_arm(strong, {}, config, "bytetrack")[0]
    return {"single-detector": single, "complete-pipeline": output}, {
        "cross_model": audit,
        "linking": links,
        "recovery": recovery,
        "births": births,
    }


def controls():
    p, record = locked()
    folder = OUT / "control-replay"
    folder.mkdir(exist_ok=False)
    results = {}
    for match in record["controls"]:
        batches, config = source_batches(match, previous_plan(), weak=True)
        output, _ = pipeline(match, batches, config, p, record)
        metrics = evaluate_identities(
            output["complete-pipeline"],
            truth_for(p["sources"][match]["labels"], list(batches)),
            list(batches),
            trackeval_root=ROOT / "outputs/dependencies/TrackEval",
        )
        expected = record["controls"][match]["metrics"]
        if any(
            metrics[k] != expected[k]
            for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP", "CLR_FN"]
        ):
            raise ValueError(f"Frozen pipeline replay changed on {match}: {metrics}")
        results[match] = metrics
        print("CONTROL REPRODUCED", match, metrics["IDSW"], metrics["CLR_TP"], flush=True)
    write(
        folder / "receipt.json",
        {
            "metrics": results,
            "same_previous_controls_verified": True,
            "evaluation_plan_sha256": sha256_file(OUT / "evaluation-plan.json"),
        },
    )


def acquire():
    p, record = locked()
    checked()
    candidate = json.loads((OUT / "candidate.json").read_text())
    if (
        sha256_file(Path(candidate["checkpoint"])) != candidate["sha256"]
        or not (OUT / "control-replay/receipt.json").exists()
    ):
        raise ValueError("Selected new model or control replay missing")
    torch.set_num_threads(4)
    for match in record["controls"]:
        folder = OUT / "raw" / match
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "manifest.json").exists():
            continue
        for kind in ["video", "labels"]:
            if (
                sha256_file(Path(p["sources"][match][kind]))
                != p["sources"][match][kind + "_sha256"]
            ):
                raise ValueError("Frozen evaluation source changed")
        config = configuration(match, candidate=p["initial"])
        detector = RFDETRDetector(
            replace(
                config.detector,
                checkpoint_path=candidate["checkpoint"],
                threshold=0.15,
                class_thresholds={0: 0.15},
            )
        )
        capture = cv2.VideoCapture(p["sources"][match]["video"])
        chunks = []
        try:
            if capture.get(cv2.CAP_PROP_FPS) != 25:
                raise ValueError("Evaluation source timing changed")
            for start in range(0, record["frames"], record["chunk_frames"]):
                path = folder / f"frames-{start:05d}.jsonl"
                receipt = path.with_suffix(".json")
                if receipt.exists():
                    entry = json.loads(receipt.read_text())
                    if sha256_file(path) != entry["sha256"]:
                        raise ValueError("Completed inference chunk changed")
                    chunks.append(entry)
                    continue
                if path.exists():
                    raise ValueError("Partial inference chunk retained; inspect before resuming")
                capture.set(cv2.CAP_PROP_POS_FRAMES, start)
                with path.open("x", encoding="utf-8") as stream:
                    for frame in range(
                        start, min(start + record["chunk_frames"], record["frames"])
                    ):
                        ok, image = capture.read()
                        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                            raise ValueError("Missing or misaligned new-model evaluation frame")
                        rows = detector.detect(
                            image, frame_index=frame, timestamp_seconds=frame / 25
                        )
                        stream.write(
                            json.dumps(
                                {"frame_index": frame, "detections": [r.to_dict() for r in rows]}
                            )
                            + "\n"
                        )
                entry = {
                    "file": path.name,
                    "sha256": sha256_file(path),
                    "start": start,
                    "stop": min(start + record["chunk_frames"], record["frames"]),
                }
                write(receipt, entry)
                chunks.append(entry)
                write(
                    OUT / "status.json",
                    {
                        "status": "testing_new_weights",
                        "source": match,
                        "frames": entry["stop"],
                        "total": record["frames"],
                        "default_changed": False,
                    },
                    exclusive=False,
                )
                print("NEW MODEL VIDEO", match, entry["stop"], "/", record["frames"], flush=True)
        finally:
            capture.release()
        write(
            folder / "manifest.json",
            {
                "chunks": chunks,
                "candidate_sha256": candidate["sha256"],
                "source_video_sha256": p["sources"][match]["video_sha256"],
            },
        )
        del detector
        torch.cuda.empty_cache()


def cohort_metrics(rows, truth, frames):
    grouped = defaultdict(list)
    for row in rows:
        if (
            row.label == "player"
            and row.track_id is not None
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            grouped[row.frame_index].append(row)
    counts = defaultdict(Counter)
    for frame in frames:
        boxes = np.array([box for _, box in truth[frame]], float).reshape(-1, 4)
        detections = grouped[frame]
        iou = box_iou_matrix(
            boxes,
            np.array([[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in detections]).reshape(
                -1, 4
            ),
        )
        a, b = linear_sum_assignment(np.where(iou >= 0.5, 1000 + iou, 0), maximize=True)
        matched = set(a[iou[a, b] >= 0.5].tolist())
        overlaps = box_iou_matrix(boxes, boxes)
        np.fill_diagonal(overlaps, 0)
        for index, box in enumerate(boxes):
            tiny = box[3] - box[1] < 40
            overlap = overlaps[index].max() >= 0.1
            labels = (
                ["all"]
                + (["tiny"] if tiny else [])
                + (["overlapping-boxes"] if overlap else [])
                + (["tiny-and-overlap"] if tiny and overlap else [])
            )
            for label in labels:
                counts[label].update(
                    total=1, matched=int(index in matched), missed=int(index not in matched)
                )
    return {
        name: {**values, "recall": values["matched"] / max(1, values["total"])}
        for name, values in counts.items()
    }


def evaluate():
    p, record = locked()
    candidate = json.loads((OUT / "candidate.json").read_text())
    destination = OUT / "evaluation"
    destination.mkdir(exist_ok=False)
    results = {}
    for match in record["controls"]:
        folder = OUT / "raw" / match
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["candidate_sha256"] != candidate["sha256"]:
            raise ValueError("New inference came from a different checkpoint")
        config = configuration(match, candidate=p["initial"])
        field = field_filter(match, config, p, record)
        batches = {}
        for entry in manifest["chunks"]:
            path = folder / entry["file"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError("New measured inference changed")
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    value = json.loads(line)
                    frame = value["frame_index"]
                    if frame != len(batches):
                        raise ValueError("Noncontiguous or duplicate evaluation frames")
                    rows = [Detection.from_dict(row) for row in value["detections"]]
                    batches[frame] = prepare_observations(rows, config, field_filter=field)
        if len(batches) != record["frames"]:
            raise ValueError("Incomplete two-minute evaluation")
        truth = truth_for(p["sources"][match]["labels"], list(batches))
        results[match] = {}
        for threshold in sorted({0.35, candidate["threshold"]}):
            arms, audit = pipeline(match, batches, config, p, record, threshold=threshold)
            for name, rows in arms.items():
                key = f"{name}-threshold{threshold}"
                target = destination / match / key
                target.mkdir(parents=True)
                path = target / "predictions.jsonl"
                with path.open("x", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row.to_dict()) + "\n")
                if name == "complete-pipeline":
                    write(target / "audit.json", audit)
                metrics = evaluate_identities(
                    rows,
                    truth,
                    list(batches),
                    trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                )
                control = record["controls"][match]["metrics"]
                precision = metrics["CLR_TP"] / max(1, metrics["CLR_TP"] + metrics["CLR_FP"])
                control_precision = control["CLR_TP"] / (control["CLR_TP"] + control["CLR_FP"])
                guards = {
                    "missed_observations_20pct_lower": metrics["CLR_FN"] <= 0.8 * control["CLR_FN"],
                    "precision_within_half_point": precision >= control_precision - 0.005,
                    "switches_10pct_lower": metrics["IDSW"] <= 0.9 * control["IDSW"],
                    "IDF1_nondecreasing": metrics["IDF1"] >= control["IDF1"],
                    "HOTA_nondecreasing": metrics["HOTA"] >= control["HOTA"],
                }
                results[match][key] = {
                    "metrics": metrics,
                    "guards": guards,
                    "predictions_sha256": sha256_file(path),
                    "checkpoint_sha256": candidate["sha256"],
                    "offline": name == "complete-pipeline",
                    "geometric_cohort_diagnostic": cohort_metrics(rows, truth, list(batches)),
                    "cohort_limits": "Independent maximum-cardinality IoU.5 matching; not identity-aware CLEAR assignment and not visibility annotations.",
                }
                print(
                    "FOCUSED MODEL RESULTS",
                    match,
                    key,
                    json.dumps(metrics),
                    "guards",
                    guards,
                    flush=True,
                )
    write(
        destination / "comparison.json",
        {
            "sequences": results,
            "controls": record["controls"],
            "candidate": candidate,
            "default_changed": False,
            "final_reserve_opened": False,
            "source_sha256": sha256_file(Path(__file__)),
        },
    )
    write(
        OUT / "status.json",
        {
            "status": "training_and_both_video_tests_completed",
            "default_changed": False,
            "results": str(destination / "comparison.json"),
        },
        exclusive=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "controls", "acquire", "evaluate"])
    {"prepare": prepare, "controls": controls, "acquire": acquire, "evaluate": evaluate}[
        parser.parse_args().stage
    ]()
