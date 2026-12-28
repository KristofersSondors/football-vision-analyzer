"""Independently check actual weak input coverage and enumerate every frozen result."""

import json
from pathlib import Path

from expanded_player_detector import write
from improve_player_continuity import OUT, plan

from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file


def verify_weak_inputs(match, record):
    folder = OUT / "weak-inputs" / match
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["checkpoint_sha256"] != record["candidate"]["sha256"]:
        raise ValueError("Weak observations came from another model")
    seen_frames, seen_ids = set(), set()
    count = 0
    expected_start = 0
    for chunk in manifest["chunks"]:
        if chunk["start"] != expected_start:
            raise ValueError("Weak input chunk is missing, reordered or repeated")
        expected_stop = min(expected_start + record["chunk_frames"], record["frames"])
        if chunk["stop"] != expected_stop:
            raise ValueError("Unexpected weak chunk range")
        path = folder / chunk["file"]
        if path.parent != folder or sha256_file(path) != chunk["sha256"]:
            raise ValueError("Weak source checksum or location changed")
        chunk_frames, chunk_count = [], 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                value = json.loads(line)
                frame = value["frame_index"]
                if frame in seen_frames:
                    raise ValueError("A source frame was repeated")
                seen_frames.add(frame)
                chunk_frames.append(frame)
                for fields in value["detections"]:
                    row = Detection.from_dict(fields)
                    if (
                        row.frame_index != frame
                        or abs(row.timestamp_seconds - frame / 25) > 1e-9
                        or row.label != "player"
                        or row.track_id is not None
                        or not record["weak_floor"] <= row.confidence < 0.35
                        or not row.detection_id.startswith("weak-")
                        or row.detection_id in seen_ids
                    ):
                        raise ValueError("Weak source identity, score or timestamp is invalid")
                    seen_ids.add(row.detection_id)
                    chunk_count += 1
        if chunk_frames != list(range(expected_start, expected_stop)):
            raise ValueError("Actual weak source frames do not cover the chunk exactly")
        if chunk_count != chunk["weak_observations"]:
            raise ValueError("Weak observation receipt count changed")
        count += chunk_count
        expected_start = expected_stop
    if seen_frames != set(range(record["frames"])):
        raise ValueError("Actual weak source frames are incomplete")
    return {
        "frames": len(seen_frames),
        "weak_observations": count,
        "manifest_sha256": sha256_file(folder / "manifest.json"),
        "all_chunk_checksums_verified": True,
        "no_track_ids_or_promoted_scores_in_input": True,
    }


def main():
    record = plan()
    report = {
        "inputs": {},
        "arms": {},
        "eligible_on_both": [],
        "beneficial_on_both_vs_trained": [],
        "default_changed": False,
    }
    for match in record["inputs"]:
        report["inputs"][match] = verify_weak_inputs(match, record)
    for prefix, path in [
        ("", OUT / "high-screen/comparison.json"),
        ("", OUT / "weak-screen/comparison.json"),
        ("", OUT / "offline-fragment-v1/high-screen/comparison.json"),
        ("", OUT / "offline-fragment-v1/weak-screen/comparison.json"),
        ("motion-high-", OUT / "motion-method-controls-v1/high-screen/comparison.json"),
        ("motion-weak-", OUT / "motion-method-controls-v1/weak-screen/comparison.json"),
        ("", OUT / "two-sided-observed-recovery-v1/screen/118575/comparison.json"),
        ("", OUT / "two-sided-observed-recovery-v1/screen/132831/comparison.json"),
        ("cross-model-", OUT / "cross-model-observed-recovery-v1/screen/comparison.json"),
        ("", OUT / "near-touchline-exclusion-v1/screen/comparison.json"),
        ("", OUT / "combined-candidate-v1/screen/comparison.json"),
        ("", OUT / "confirmed-births-v1/screen/comparison.json"),
    ]:
        if not path.exists():
            continue
        value = json.loads(path.read_text())
        for match, arms in value["sequences"].items():
            for name, result in arms.items():
                offline = result.get("offline_future_observations", False)
                base = path.parent if path.parent.name == match else path.parent / match
                prediction_file = (
                    base / name / "predictions.jsonl"
                    if offline or result.get("prediction_layout") == "folder"
                    else base / f"{name}.jsonl"
                )
                expected = result.get("predictions_sha256", result.get("tracked_sha256"))
                if sha256_file(prediction_file) != expected:
                    raise ValueError("Scored prediction file changed")
                destination = report["arms"].setdefault(prefix + name, {})
                destination[match] = {
                    "metrics": result["metrics"],
                    "guards": result["guards"],
                    "receipt": str(path.relative_to(OUT)),
                    "prediction_file": str(prediction_file.relative_to(OUT)),
                    "prediction_sha256": expected,
                    "offline_future_observations": offline,
                }
    for name, sequences in report["arms"].items():
        if set(sequences) == set(record["inputs"]) and all(
            all(r["guards"].values()) for r in sequences.values()
        ):
            report["eligible_on_both"].append(name)
        beneficial = set(sequences) == set(record["inputs"])
        for match, result in sequences.items():
            m = result["metrics"]
            high = record["inputs"][match]["controls"]["trained"]
            beneficial = beneficial and (
                m["CLR_TP"] > high["CLR_TP"]
                and m["IDSW"] < high["IDSW"]
                and m["CLR_TP"] / (m["CLR_TP"] + m["CLR_FP"])
                >= high["CLR_TP"] / (high["CLR_TP"] + high["CLR_FP"])
                and m["IDF1"] >= high["IDF1"]
                and m["HOTA"] >= high["HOTA"]
            )
        if beneficial:
            report["beneficial_on_both_vs_trained"].append(name)
    report["beneficial_on_both_vs_trained"].sort(
        key=lambda name: -sum(r["metrics"]["IDF1"] for r in report["arms"][name].values())
    )
    report["eligible_on_both"].sort(
        key=lambda name: (
            -sum(r["metrics"]["IDF1"] for r in report["arms"][name].values()),
            sum(r["metrics"]["IDSW"] for r in report["arms"][name].values()),
            any(r["offline_future_observations"] for r in report["arms"][name].values()),
        )
    )
    report["verifier_sha256"] = sha256_file(Path(__file__))
    write(OUT / "verification.json", report, exclusive=False)
    completed = all(
        (OUT / relative).exists()
        for relative in [
            "high-screen/comparison.json",
            "weak-screen/comparison.json",
            "offline-fragment-v1/high-screen/comparison.json",
            "offline-fragment-v1/weak-screen/comparison.json",
            "motion-method-controls-v1/high-screen/comparison.json",
            "motion-method-controls-v1/weak-screen/comparison.json",
            "two-sided-observed-recovery-v1/screen/118575/comparison.json",
            "two-sided-observed-recovery-v1/screen/132831/comparison.json",
            "cross-model-observed-recovery-v1/screen/comparison.json",
            "near-touchline-exclusion-v1/screen/comparison.json",
            "combined-candidate-v1/screen/comparison.json",
            "confirmed-births-v1/screen/comparison.json",
        ]
    )
    write(
        OUT / "status.json",
        {
            "status": "development_comparisons_completed"
            if completed
            else "comparisons_incomplete",
            "eligible_on_both": report["eligible_on_both"],
            "beneficial_on_both_vs_trained": report["beneficial_on_both_vs_trained"],
            "new_time_confirmation_needed": bool(report["eligible_on_both"]),
            "default_changed": False,
            "reserved_final_opened": False,
        },
        exclusive=False,
    )
    print(
        json.dumps(
            {"inputs": report["inputs"], "eligible_on_both": report["eligible_on_both"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
