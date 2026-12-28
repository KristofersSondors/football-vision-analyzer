"""Verify the camera-scale trial, including an honest no-candidate completion."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from benchmark_native_player_details import truth_for
from evaluate_hard_player_detector import cohort_metrics
from expanded_player_detector import ROOT, write
from fit_camera_scale_players import checked
from prepare_camera_scale_players import OUT
from test_camera_scale_players import record

from football_vision.common.schemas import Detection
from football_vision.evaluation.camera_scale_validation import (
    camera_scale_counts,
    camera_validation_guards,
)
from football_vision.evaluation.player_detection_diagnostics import complete_detection_counts
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.training.camera_scale_players import covering_epoch_indices


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measurement_key(row):
    return (
        row.frame_index,
        row.timestamp_seconds,
        row.label,
        row.source_class_id,
        row.confidence,
        row.bbox.x1,
        row.bbox.y1,
        row.bbox.x2,
        row.bbox.y2,
    )


def verify_epochs(p):
    data = load(OUT / "dataset/train/_annotations.coco.json")
    ids = sorted(r["id"] for r in data["images"])
    expected_cohorts = dict(Counter(r["sampling_cohort"] for r in data["images"]))
    fitted = load(OUT / "fit-completed.json")
    if len(fitted["epochs"]) != p["training"]["epochs"]:
        raise ValueError("Not every declared epoch completed")
    initialization, gradients = load(OUT / "initialization.json"), load(OUT / "gradient-proof.json")
    if (
        initialization["trainable_parameters"] < 30_000_000
        or not gradients["nonzero_backbone_tensors"]
        or not gradients["nonzero_head_tensors"]
    ):
        raise ValueError("Full detector learning not established")
    with torch.serialization.safe_globals([argparse.Namespace]):
        initial = torch.load(p["initial"]["checkpoint"], map_location="cpu", weights_only=True)[
            "model"
        ]
    epochs = []
    for number, entry in enumerate(fitted["epochs"], 1):
        if entry["epoch"] != number or sha256_file(Path(entry["checkpoint"])) != entry["sha256"]:
            raise ValueError("Saved epoch identity or checksum differs")
        draws = load(OUT / f"draws-epoch-{number:02d}.json")
        positions = covering_epoch_indices(len(ids), seed=p["seed"], epoch=number - 1)
        if draws["source_positions"] != positions or draws["source_image_ids"] != [
            ids[i] for i in positions
        ]:
            raise ValueError("Planned complete image exposure differs")
        actual = load(OUT / f"actual-draws-epoch-{number:02d}.json")
        if (
            actual["images"] != len(ids)
            or actual["cohorts"] != expected_cohorts
            or {int(k): v for k, v in actual["source_image_counts"].items()}
            != dict.fromkeys(ids, 1)
        ):
            raise ValueError("Actual epoch omitted or repeated a training image")
        with torch.serialization.safe_globals([argparse.Namespace]):
            saved = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
        if saved["epoch"] != number - 1 or set(saved["model"]) != set(initial):
            raise ValueError("Exported detector structure or epoch differs")
        changed = [
            key for key, value in saved["model"].items() if not torch.equal(value, initial[key])
        ]
        values = {
            "changed_tensors": len(changed),
            "changed_backbone_tensors": sum("backbone" in key for key in changed),
            "changed_head_tensors": sum("class_embed" in key for key in changed),
        }
        if any(values[key] != entry[key] or not values[key] for key in values) or any(
            not torch.isfinite(v).all() for v in saved["model"].values()
        ):
            raise ValueError("Learned model tensors differ from claimed updates")
        epochs.append(
            {"epoch": number, **values, "every_image_once": True, "sha256": entry["sha256"]}
        )
        del saved
    return epochs


def verify_validation():
    selection = load(OUT / "validation-selection.json")
    for result in selection["results"].values():
        if sha256_file(Path(result["model"]["checkpoint"])) != result["model"]["sha256"]:
            raise ValueError("Validation used a changed model export")
        for split in ["valid", "aligned_valid"]:
            data = load(OUT / "dataset" / split / "_annotations.coco.json")
            annotations = defaultdict(list)
            for row in data["annotations"]:
                x, y, w, h = row["bbox"]
                annotations[row["image_id"]].append([x, y, x + w, y + h])
            receipt = result["prediction_files"][split]
            path = OUT / receipt["path"]
            if sha256_file(path) != receipt["sha256"]:
                raise ValueError("Validation predictions changed")
            predictions = [json.loads(line) for line in path.read_text().splitlines()]
            if [r["image_id"] for r in predictions] != [r["id"] for r in data["images"]]:
                raise ValueError("Validation view coverage differs")
            counts = Counter()
            for image, prediction in zip(data["images"], predictions, strict=True):
                rows = [Detection.from_dict(r) for r in prediction["detections"]]
                if any(
                    r.frame_index != image["source_frame"]
                    or r.track_id is not None
                    or not np.float16(r.confidence) > np.float16(0.35)
                    for r in rows
                ):
                    raise ValueError("Invalid validation measurement or legacy score policy")
                counts.update(
                    camera_scale_counts(
                        annotations[image["id"]],
                        [[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence] for r in rows],
                        threshold=0.35,
                        width=image["width"],
                        height=image["height"],
                    )
                )
            if complete_detection_counts(counts) != result["counts"][split]:
                raise ValueError("Recomputed validation counts differ")
    baseline = selection["results"]["0"]["counts"]
    eligible = []
    for epoch, result in selection["results"].items():
        if epoch != "0":
            guards = camera_validation_guards(result["counts"], baseline)
            if guards != result["guards"]:
                raise ValueError("Recomputed validation gates differ")
            if all(guards.values()):
                eligible.append(result)
    chosen = (
        max(
            eligible,
            key=lambda r: (
                r["counts"]["aligned_valid"]["TP"],
                r["counts"]["valid"]["TP"],
                sum(v["precision"] for v in r["counts"].values()),
                -r["model"]["epoch"],
            ),
        )
        if eligible
        else None
    )
    if chosen != selection["candidate"] or selection["full_videos_used_for_selection"]:
        raise ValueError("Candidate was not the declared validation-only selection")
    if chosen is None and (OUT / "candidate.json").exists():
        raise ValueError("Failed validation cannot produce a runtime candidate")
    if chosen is not None and load(OUT / "candidate.json")["sha256"] != chosen["model"]["sha256"]:
        raise ValueError("Declared candidate is not the validation winner")
    return selection


def verify_videos(p, old):
    comparison = load(OUT / "evaluation/comparison.json")
    candidate = load(OUT / "candidate.json")
    if comparison["candidate"] != candidate or set(comparison["sequences"]) != {"118575", "132831"}:
        raise ValueError("Different candidate or missing development sequence")
    proofs = {}
    for match, arms in comparison["sequences"].items():
        if set(arms) != {"single-detector", "complete-pipeline"}:
            raise ValueError("A declared tracking arm is missing")
        folder = OUT / "raw" / match
        manifest = load(folder / "manifest.json")
        if (
            manifest["candidate_sha256"] != candidate["sha256"]
            or manifest["source_video_sha256"] != p["sources"][match]["video_sha256"]
        ):
            raise ValueError("Inference input/checkpoint identity changed")
        measured, frames = {}, []
        for chunk in manifest["chunks"]:
            path = folder / chunk["file"]
            if path.resolve().parent != folder.resolve() or sha256_file(path) != chunk["sha256"]:
                raise ValueError("Raw inference chunk changed")
            chunk_frames = []
            for line in path.read_text().splitlines():
                value = json.loads(line)
                chunk_frames.append(value["frame_index"])
                for item in value["detections"]:
                    row = Detection.from_dict(item)
                    if (
                        row.detection_id in measured
                        or row.frame_index != value["frame_index"]
                        or abs(row.timestamp_seconds - row.frame_index / 25) > 1e-9
                        or row.track_id is not None
                    ):
                        raise ValueError("Invalid actual model observation")
                    measured[row.detection_id] = measurement_key(row)
            if chunk_frames != list(range(chunk["start"], chunk["stop"])):
                raise ValueError("Actual chunk frame range differs")
            frames.extend(chunk_frames)
        if frames != list(range(3000)):
            raise ValueError("Incomplete or repeated development frame")
        original_spec = old["region"]["original_streams"][match]
        original_path = Path(original_spec["path"])
        if sha256_file(original_path) != original_spec["sha256"]:
            raise ValueError("Old supporting observations changed")
        original = {}
        for line in original_path.read_text().splitlines():
            row = Detection.from_dict(json.loads(line))
            original["original-recovery-" + row.detection_id] = measurement_key(row)
        truth = truth_for(p["sources"][match]["labels"], frames)
        proofs[match] = {}
        for arm, result in arms.items():
            path = OUT / "evaluation" / match / arm / "predictions.jsonl"
            if sha256_file(path) != result["predictions_sha256"]:
                raise ValueError("Scored predictions changed")
            rows = [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]
            if len({row.detection_id for row in rows}) != len(rows):
                raise ValueError("Repeated output observation")
            for row in rows:
                source = original if row.detection_id.startswith("original-recovery-") else measured
                if measurement_key(row) != source.get(row.detection_id):
                    raise ValueError(
                        "Output geometry, score or timing is not an actual measurement"
                    )
                if (
                    source is measured
                    and row.confidence >= 0.35
                    and not np.float16(row.confidence) > np.float16(0.35)
                ):
                    raise ValueError("New output does not match the frozen legacy admission policy")
            metrics = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            if (
                metrics != result["metrics"]
                or cohort_metrics(rows, truth, frames) != result["geometric_cohorts"]
            ):
                raise ValueError("Independently recomputed tracking metrics differ")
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
            if guards != result["guards"]:
                raise ValueError("Reported video improvement gates differ")
            proofs[match][arm] = {
                "metrics_recomputed": True,
                "measurements_verified": len(rows),
                "predictions_sha256": result["predictions_sha256"],
            }
    return proofs, [
        arm
        for arm in ["single-detector", "complete-pipeline"]
        if all(
            all(comparison["sequences"][match][arm]["guards"].values())
            for match in comparison["sequences"]
        )
    ]


def main():
    p = checked()
    _, _, old, _ = record()
    torch.set_num_threads(4)
    audit = load(OUT / "dataset-independent-audit.json")
    if (
        audit["dataset_ledger_sha256"] != sha256_file(OUT / "dataset-ledger.json")
        or not audit["original_validation_unchanged"]
    ):
        raise ValueError("Data audit changed")
    epochs = verify_epochs(p)
    selection = verify_validation()
    ran = selection["candidate"] is not None
    video_proof, passing = verify_videos(p, old) if ran else ({}, [])
    presets = {
        "configs/player-high-detail-night.json": "4474e05073cb978ab738d75b8466eb848b558c5afb3922bd4a7ebee5e852f617",
        "configs/player-high-detail-day-118575.json": "7a29ee20d022b236406d221d709679b6aed20f7d3ec717efcd544a8c91605c31",
    }
    if any(sha256_file(ROOT / path) != expected for path, expected in presets.items()):
        raise ValueError("A selected runtime preset changed")
    result = {
        "status": "independently_verified",
        "epochs": epochs,
        "full_video_tests_ran": ran,
        "passing_arms_on_both": passing,
        "video_proof": video_proof,
        "validation_selection_sha256": sha256_file(OUT / "validation-selection.json"),
        "dataset_audit_sha256": sha256_file(OUT / "dataset-independent-audit.json"),
        "verifier_sha256": sha256_file(Path(__file__)),
        "default_changed": False,
        "sealed_reserves_opened": False,
    }
    write(OUT / "verification.json", result)
    write(
        OUT / "status.json",
        {
            "status": "trial_completed_independently_verified",
            "full_video_tests_ran": ran,
            "passing_arms_on_both": passing,
            "default_changed": False,
        },
        exclusive=False,
    )
    print("CAMERA TRIAL VERIFIED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
