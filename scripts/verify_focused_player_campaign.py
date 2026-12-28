"""Verify completed focused training and both measured video comparisons.

Optional waiting chains this read-only verification after the existing controller;
it never starts training, selects another model or changes tracking settings.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import psutil
from benchmark_native_player_details import truth_for
from evaluate_hard_player_detector import cohort_metrics, locked
from expanded_player_detector import ROOT, write
from fit_hard_player_detector import checked
from improve_player_continuity import OUT as PREVIOUS
from prepare_hard_player_detector import OUT
from run_focused_player_campaign import already_complete

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.training.hard_player_sampling import balanced_epoch_indices


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wait_for_completion(timeout_seconds=4 * 3600):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        state = load(OUT / "campaign-status.json")
        if state["status"] == "completed":
            return
        if state["status"] != "running":
            raise ValueError(f"Controller stopped: {state}")
        pid = state["controller_pid"]
        if not psutil.pid_exists(pid):
            if load(OUT / "campaign-status.json")["status"] == "completed":
                return
            raise ValueError("Controller disappeared; stale status is not completed training")
        try:
            command = psutil.Process(pid).cmdline()
        except psutil.NoSuchProcess:
            if load(OUT / "campaign-status.json")["status"] == "completed":
                return
            raise
        if not any("run_focused_player_campaign.py" in part for part in command):
            raise ValueError("Controller PID belongs to another process")
        time.sleep(10)
    raise TimeoutError("Focused campaign did not finish within four hours")


def verify_epochs(p):
    import torch

    torch.set_num_threads(4)
    fit = load(OUT / "fit-completed.json")
    if len(fit["epochs"]) != p["training"]["epochs"]:
        raise ValueError("Incomplete epoch history")
    with torch.serialization.safe_globals([argparse.Namespace]):
        initial = torch.load(p["initial"]["checkpoint"], map_location="cpu", weights_only=True)[
            "model"
        ]
    data = load(OUT / "dataset/train/_annotations.coco.json")
    by_id = {row["id"]: row["sampling_cohort"] for row in data["images"]}
    pools = {}
    for position, identity in enumerate(sorted(by_id)):
        pools.setdefault(by_id[identity], []).append(position)
    epochs = []
    for number, epoch in enumerate(fit["epochs"], 1):
        if number != epoch["epoch"]:
            raise ValueError("Epoch receipt order changed")
        checkpoint = Path(epoch["checkpoint"])
        if sha256_file(checkpoint) != epoch["sha256"]:
            raise ValueError("Epoch checkpoint hash differs")
        with torch.serialization.safe_globals([argparse.Namespace]):
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["epoch"] != number - 1 or set(saved["model"]) != set(initial):
            raise ValueError("Epoch checkpoint metadata differs")
        changes = [
            key for key, value in saved["model"].items() if not torch.equal(value, initial[key])
        ]
        counts = {
            "changed_tensors": len(changes),
            "changed_backbone_tensors": sum("backbone" in key for key in changes),
            "changed_head_tensors": sum("class_embed" in key for key in changes),
        }
        if any(counts[key] != epoch[key] or not counts[key] for key in counts):
            raise ValueError("Actual saved weight changes differ from training proof")
        for value in saved["model"].values():
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite saved model weights")
        indices, expected = balanced_epoch_indices(
            pools, seed=p["seed"], epoch=number - 1, quota=p["quota"]
        )
        planned = load(OUT / f"draws-epoch-{number:02d}.json")
        actual = load(OUT / f"actual-draws-epoch-{number:02d}.json")
        if (
            planned["source_positions"] != indices
            or planned["cohorts"] != expected
            or actual != expected
        ):
            raise ValueError("Planned or actual epoch sampling differs from frozen recipe")
        epochs.append(
            {"epoch": number, **counts, "actual_draws": actual, "sha256": epoch["sha256"]}
        )
        del saved
    return epochs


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


def verify_video(match, candidate, record, results, p):
    folder = OUT / "raw" / match
    manifest = load(folder / "manifest.json")
    if (
        manifest["candidate_sha256"] != candidate["sha256"]
        or manifest["source_video_sha256"] != p["sources"][match]["video_sha256"]
    ):
        raise ValueError("Inference manifest checkpoint/source mismatch")
    raw, frame_numbers = {}, []
    for chunk in manifest["chunks"]:
        path = folder / chunk["file"]
        if path.resolve().parent != folder.resolve() or sha256_file(path) != chunk["sha256"]:
            raise ValueError("Inference chunk path/hash mismatch")
        frames = []
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            frame = entry["frame_index"]
            frames.append(frame)
            for fields in entry["detections"]:
                row = Detection.from_dict(fields)
                if (
                    row.frame_index != frame
                    or abs(row.timestamp_seconds - frame / 25) > 1e-9
                    or row.track_id is not None
                    or row.confidence < record["raw_floor"]
                ):
                    raise ValueError("Invalid raw model measurement")
                if row.detection_id in raw:
                    raise ValueError("Repeated source measurement ID")
                raw[row.detection_id] = measurement_key(row)
        if frames != list(range(chunk["start"], chunk["stop"])):
            raise ValueError("Actual chunk frame coverage differs from receipt")
        frame_numbers.extend(frames)
    if frame_numbers != list(range(record["frames"])):
        raise ValueError("Duplicate, missing or reordered evaluation frame")
    old_spec = record["region"]["original_streams"][match]
    old_path = Path(old_spec["path"])
    if sha256_file(old_path) != old_spec["sha256"]:
        raise ValueError("Original supporting observations changed")
    old = {}
    for line in old_path.read_text(encoding="utf-8").splitlines():
        row = Detection.from_dict(json.loads(line))
        old["original-recovery-" + row.detection_id] = measurement_key(row)
    truth = truth_for(p["sources"][match]["labels"], frame_numbers)
    arms = {}
    for name, result in results.items():
        path = OUT / "evaluation" / match / name / "predictions.jsonl"
        if sha256_file(path) != result["predictions_sha256"]:
            raise ValueError("Scored prediction file differs")
        rows, seen, sources = [], set(), Counter()
        for line in path.read_text(encoding="utf-8").splitlines():
            row = Detection.from_dict(json.loads(line))
            if row.detection_id in seen:
                raise ValueError("Repeated exported measurement")
            seen.add(row.detection_id)
            original = row.detection_id.startswith("original-recovery-")
            source = old if original else raw
            if row.detection_id not in source or measurement_key(row) != source[row.detection_id]:
                raise ValueError(
                    "Exported coordinates, scores or timing were not actually measured"
                )
            sources["original_corroboration" if original else "new_detector"] += 1
            rows.append(row)
        metrics = evaluate_identities(
            rows, truth, frame_numbers, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        if (
            metrics != result["metrics"]
            or cohort_metrics(rows, truth, frame_numbers) != result["geometric_cohort_diagnostic"]
        ):
            raise ValueError("Independently recomputed evaluation differs")
        control = record["controls"][match]["metrics"]
        precision = metrics["CLR_TP"] / max(1, metrics["CLR_TP"] + metrics["CLR_FP"])
        control_precision = control["CLR_TP"] / (control["CLR_TP"] + control["CLR_FP"])
        expected_guards = {
            "missed_observations_20pct_lower": metrics["CLR_FN"] <= 0.8 * control["CLR_FN"],
            "precision_within_half_point": precision >= control_precision - 0.005,
            "switches_10pct_lower": metrics["IDSW"] <= 0.9 * control["IDSW"],
            "IDF1_nondecreasing": metrics["IDF1"] >= control["IDF1"],
            "HOTA_nondecreasing": metrics["HOTA"] >= control["HOTA"],
        }
        if expected_guards != result["guards"]:
            raise ValueError("Recorded improvement gates differ from recomputed counts")
        arms[name] = {
            "measurements_verified": dict(sources),
            "metrics_recomputed": True,
            "predictions_sha256": result["predictions_sha256"],
        }
    old_result = record["controls"][match]
    old_prediction = PREVIOUS / old_result["prediction_file"]
    if sha256_file(old_prediction) != old_result["prediction_sha256"]:
        raise ValueError("Previous control predictions changed")
    previous_rows = [
        Detection.from_dict(json.loads(line)) for line in old_prediction.read_text().splitlines()
    ]
    return {
        "raw_frames": len(frame_numbers),
        "raw_measurements": len(raw),
        "arms": arms,
        "previous_geometric_cohorts": cohort_metrics(previous_rows, truth, frame_numbers),
    }


def main(wait):
    if wait:
        write(
            OUT / "verification-status.json", {"status": "waiting_for_controller"}, exclusive=False
        )
        wait_for_completion()
    write(
        OUT / "verification-status.json",
        {"status": "verifying_completed_experiment"},
        exclusive=False,
    )
    p = checked()
    _, record = locked()
    for stage in ["fit", "select", "acquire", "evaluate"]:
        if not already_complete(stage):
            raise ValueError(f"Stage incomplete: {stage}")
    if not load(OUT / "dataset-independent-audit.json")[
        "validation_pixels_and_annotations_unchanged"
    ]:
        raise ValueError("Independent dataset audit absent")
    epochs = verify_epochs(p)
    comparison = load(OUT / "evaluation/comparison.json")
    candidate = load(OUT / "candidate.json")
    if comparison["candidate"] != candidate:
        raise ValueError("Comparison used another selected checkpoint")
    fit = load(OUT / "fit-completed.json")
    chosen = [epoch for epoch in fit["epochs"] if epoch["epoch"] == candidate["epoch"]]
    if len(chosen) != 1 or any(
        candidate[key] != chosen[0][key] for key in ["checkpoint", "sha256"]
    ):
        raise ValueError("Selected model is not a verified newly trained epoch")
    if (
        candidate["fit_receipt_sha256"] != sha256_file(OUT / "fit-completed.json")
        or candidate["both_video_results_used_for_selection"]
    ):
        raise ValueError("Checkpoint selection evidence changed")
    expected_arms = {
        f"{arm}-threshold{threshold}"
        for threshold in {0.35, candidate["threshold"]}
        for arm in ["single-detector", "complete-pipeline"]
    }
    if set(comparison["sequences"]) != {"118575", "132831"} or any(
        set(arms) != expected_arms for arms in comparison["sequences"].values()
    ):
        raise ValueError("Declared evaluation arms missing or replaced")
    sequences = {
        match: verify_video(match, candidate, record, arms, p)
        for match, arms in comparison["sequences"].items()
    }
    expected_presets = {
        "configs/player-high-detail-night.json": "4474e05073cb978ab738d75b8466eb848b558c5afb3922bd4a7ebee5e852f617",
        "configs/player-high-detail-day-118575.json": "7a29ee20d022b236406d221d709679b6aed20f7d3ec717efcd544a8c91605c31",
    }
    if any(sha256_file(ROOT / name) != expected for name, expected in expected_presets.items()):
        raise ValueError("Selected runtime preset changed")
    passing = [
        name
        for name in sorted(expected_arms)
        if all(all(comparison["sequences"][match][name]["guards"].values()) for match in sequences)
    ]
    result = {
        "epochs": epochs,
        "sequences": sequences,
        "candidate": candidate,
        "passing_incremental_arms_on_both": passing,
        "default_changed": False,
        "preset_hashes_unchanged": expected_presets,
        "comparison_sha256": sha256_file(OUT / "evaluation/comparison.json"),
        "verifier_sha256": sha256_file(Path(__file__)),
        "limits": "Exposed development clips; no final or new-time reserve access. Incremental gates do not replace original unmet release requirements. No automatic promotion. Source measurement verification excludes identity fields, which are expected to change during tracking.",
    }
    write(OUT / "verification.json", result, exclusive=False)
    write(
        OUT / "verification-status.json",
        {
            "status": "independently_verified",
            "passing_incremental_arms_on_both": passing,
            "default_changed": False,
        },
        exclusive=False,
    )
    print(
        json.dumps(
            {
                "status": "independently_verified",
                "passing_incremental_arms_on_both": passing,
                "default_changed": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    try:
        main(parser.parse_args().wait)
    except Exception as error:
        write(
            OUT / "verification-status.json",
            {"status": "failed", "error": repr(error)},
            exclusive=False,
        )
        raise
