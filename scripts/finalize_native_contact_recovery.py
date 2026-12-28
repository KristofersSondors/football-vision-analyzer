"""Recheck association safety on immutable actual native model observations."""

import json
from pathlib import Path

from check_native_contact_video import ANN, ROOT, SOURCE, as_row

from football_vision.common.schemas import Detection
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.tracking.native_contact_offline import confirm_bidirectional_native_candidates
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

INFERRED = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1"
OUT = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-v2"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    previous = read_json(INFERRED / "report.json")
    provenance = read_json(INFERRED / "resume-provenance.json")
    if sha256_file(INFERRED / "resume-provenance.json") != previous["resume_provenance_sha256"]:
        raise ValueError("Resumed inference provenance changed")
    association = ROOT / "src/football_vision/tracking/native_contact_offline.py"
    snapshot = INFERRED / "source-snapshot/native_contact_offline.py"
    for path, digest in provenance["protected_inputs"].items():
        target = snapshot if Path(path) == association else Path(path)
        if sha256_file(target) != digest:
            raise ValueError(f"Source inference input changed: {target}")
    reference = read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")
    baseline_job = Path(reference["candidate_job"])
    if sha256_file(baseline_job / "manifest.json") != reference["candidate_manifest_sha256"]:
        raise ValueError("Baseline changed")
    protected = {str(p): sha256_file(p) for p in (ANN, SOURCE, association, snapshot, Path(__file__),
        INFERRED / "report.json", INFERRED / "candidates.json", INFERRED / "detections.jsonl",
        INFERRED / "reverse-crop-evidence.json", INFERRED / "resume-provenance.json",
        baseline_job / "detections.jsonl", baseline_job / "manifest.json")}
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected,
        "change": "Require adjacency-qualified support before the extended-gap direction vote; isolated observations cannot unlock another gap.",
        "thresholds_changed": False, "training_started": False, "default_model_changed": False,
        "new_detector_inference_in_this_association_replay": False, "final_test_opened": False})
    baseline_all = [Detection.from_dict(json.loads(line)) for line in (baseline_job / "detections.jsonl").read_text().splitlines()]
    baseline = [d for d in baseline_all if d.label == "ball" and d.track_id is not None]
    candidates = read_json(INFERRED / "candidates.json")
    cuts = read_json(baseline_job / "manifest.json")["summaries"]["scene_cut_frames"]
    added, evidence = confirm_bidirectional_native_candidates(baseline, candidates, cut_frames=cuts)
    complete = sorted(baseline_all + added, key=lambda d: (d.frame_index, d.detection_id))
    (OUT / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in complete), encoding="utf-8")
    _write_json_atomic(OUT / "association-evidence.json", evidence)
    # Truth is only read after the fixed association result is complete.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    results = {}
    for name, stream in (("baseline", baseline), ("candidate", baseline + added)):
        predictions = [dict(as_row(d), image_id=mapping[d.frame_index]) for d in stream if d.frame_index in mapping]
        results[name] = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    _write_json_atomic(OUT / "report.json", {"results": results, "new_observations": len(added),
        "added_frame_indices": [d.frame_index for d in added], "baseline_observed_frames": len(baseline),
        "candidate_observed_frames": len(baseline) + len(added), "candidate_observations": len(candidates),
        "association_guard_changed_output": [d.frame_index for d in added] != previous["added_frame_indices"],
        "source_experiment": str(INFERRED), "source_report_sha256": sha256_file(INFERRED / "report.json"),
        "method": "Exact native observations from the completed resumed model check; association replay only with the isolated-evidence bug fixed. Baseline positions, confidences and identity preserved. No interpolated or hidden positions.",
        "limits": "Reused development source; only140/700 frames reviewed. Assistant inspection of the other additions is not human ground truth. Offline future evidence used; no independent match or generalization claim."})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    renderer.audit_images(SOURCE, [as_row(d) for d in added])
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "association_guard_fixed_and_scored"})
    print({name: {k: row[k] for k in ("true_positives", "false_positives", "false_negatives")}
        for name, row in results.items()}, "partial", results["candidate"]["recall_by_ball_visibility"]["visible_partial"],
        "added", [d.frame_index for d in added], flush=True)


if __name__ == "__main__":
    main()
