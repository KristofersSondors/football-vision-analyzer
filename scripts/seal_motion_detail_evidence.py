"""Freeze measured development improvements and manual-audit limits; no promotion."""
import json
from pathlib import Path

from evaluate_sparse_ball_tracks import score

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/experiments/motion-detail-evidence-20261026.json"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    results = {}
    files = []
    for name,folder in (("chelsea",ROOT/"outputs/experiments/motion-detail-replay-v1"),
                        ("france",ROOT/"outputs/experiments/motion-detail-france-v1")):
        policy = json.loads((folder/"frozen-policy.json").read_text())
        assert all(sha256_file(Path(p))==h for p,h in policy["protected_inputs"].items())
        report = json.loads((folder/"report.json").read_text())
        additions = json.loads((folder/"new-observations.json").read_text())
        assert len(additions)==31
        assert all((folder/f"visual/frame-{p['image_id']:04d}.png").exists() for p in additions)
        audit = {"assistant_visually_inspected_frames":[p["image_id"] for p in additions],
            "assessment":"Each proposed box visually supported as a football in native context and close-up; not certified ground truth.",
            "human_reviewed":False,"training_admitted":False,
            "sheet_count":len(list((folder/"visual").glob("all-additions-*.png")))}
        _write_json_atomic(folder/"assistant-visual-audit.json",audit)
        results[name] = {"reviewed_subset":report["results"],"decoded_frames":report["decoded_frames"],
            "new_observations_visual_only":len(additions),"research_only":True}
        files.extend(folder/name for name in ("report.json","frozen-policy.json","assistant-visual-audit.json",
            "baseline.observations.json","candidate.observations.json","baseline.tracked.json","candidate.tracked.json",
            "new-observations.json","comparison-browser.mp4"))
    smoke = ROOT/"outputs/experiments/motion-detail-pipeline-smoke-v1"
    status = json.loads((smoke/"report.json").read_text())
    job = Path(status["job"])
    rows = [json.loads(line) for line in (job/"detections.jsonl").read_text().splitlines()]
    labels = json.loads((ROOT/"data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json").read_text())
    actual = score(labels,rows,first_frame=0,frame_count=700)
    assert (actual["true_positives"],actual["false_positives"],actual["false_negatives"]) == (115,0,22)
    assert status["status"]=="succeeded" and status["motion_detail"]["recovered_frames"]==31
    _write_json_atomic(smoke/"sampled-integration-score.json",actual)
    files.extend((smoke/"report.json",smoke/"sampled-integration-score.json",job/"manifest.json",job/"detections.jsonl"))
    files.extend(ROOT/name for name in (
        "configs/ball-motion-detail-research-v1.json","src/football_vision/detection/motion_detail.py",
        "src/football_vision/detection/motion_detail_detector.py","src/football_vision/common/config.py",
        "src/football_vision/pipeline.py"))
    evidence = {"results":results,"integration_sampled_score":{k:actual[k] for k in ("true_positives","false_positives","false_negatives")},
        "artifact_sha256":{str(p.relative_to(ROOT)):sha256_file(p) for p in files},
        "training_started":False,"detector_weights_changed":False,"default_presets_changed":False,
        "test_opened":False,"automatic_promotion":False,
        "limitations":["Repeated development sources; not a fresh held-out match.",
            "France's 33 frames were previously selected tracker disagreements, not all 600 decoded frames.",
            "Assistant visual review is not human-approved ground truth.",
            "This is bounded detection/tracking logic, not a newly trained detector.",
            "The pitch-enabled preset has not been established as an accuracy win; controlled integration smoke disabled pitch/person passes.",
            "Active/spare identity, long occlusions, and reliable physical speed remain unresolved."]}
    _write_json_atomic(OUT,evidence)
    print(OUT,flush=True)


if __name__ == "__main__":
    main()
