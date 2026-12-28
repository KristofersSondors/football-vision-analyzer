"""Publish only the candidate which passed the predeclared later-segment gates."""

import json
import shutil
import subprocess
from pathlib import Path

from render_player_improvements import render

from football_vision.common.config import load_config
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/identity-improved-v1"
CONTROL = ROOT / "outputs/player-tracking/identity-controls-v1/nms-040"
CHECK = ROOT / "outputs/player-tracking/identity-confirmation-mild-v1"


def main():
    comparison = json.loads((CHECK / "comparison.json").read_text())
    plan = json.loads((CHECK / "locked-candidate.json").read_text())
    if not comparison["accepted"] or plan["detector"]["nms_iou_threshold"] != 0.4:
        raise ValueError("The intended candidate did not pass the locked check")
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    if config.detector.nms_iou_threshold != 0.4:
        raise ValueError("Preset must match the tested candidate")
    OUT.mkdir(parents=True, exist_ok=False)
    job = OUT / "night-selected-job"
    job.mkdir()
    shutil.copy2(CONTROL / "detections.jsonl", job / "detections.jsonl")
    state = json.loads((CONTROL / "manifest.json").read_text())
    state["job_id"] = job.name
    state["configuration"] = config.to_dict()
    state["configuration"]["tracker_runtime_name"] = "bytetrack-2.6.0"
    state["outputs"] = {"detections": str(job / "detections.jsonl")}
    state["summaries"] = {
        "selection": "NMS .4: improved identity metrics and passed later-segment guards"
    }
    state["warnings"] = [
        "Fixed-camera, match-specific boundary; not a universal preset.",
        "No team/role classification in this night preview. ID switches remain.",
        "Same-match development/confirmation checks; not an unseen-game benchmark.",
    ]
    # Prove that the candidate reuses observed boxes, not GT boxes or interpolation.
    source = (
        ROOT / "outputs/player-high-detail-night/20261028T095128Z-a6e2d315b6/raw-detections.jsonl"
    )
    raw = {
        r["detection_id"]: r
        for line in source.read_text().splitlines()
        for r in json.loads(line)["detections"]
    }
    records = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    for r in records:
        original = raw[r["detection_id"]]
        if any(
            r[k] != original[k]
            for k in ["bbox", "confidence", "frame_index", "timestamp_seconds", "label"]
        ):
            raise ValueError("An observed box or its confidence was altered")
    state["counters"] = {
        "processed_frames": 250,
        "observations": len(records),
        "tracked_observations": sum(r["track_id"] is not None for r in records),
    }
    (job / "manifest.json").write_text(json.dumps(state, indent=2))
    development = json.loads(
        (ROOT / "outputs/player-tracking/identity-controls-v1/comparison.json").read_text()
    )
    report = {
        "development": {"baseline": development["baseline"], "candidate": development["nms-040"]},
        "later_segment": comparison,
        "rejected_aggressive_candidate": str(
            ROOT / "outputs/player-tracking/identity-confirmation-v1/comparison.json"
        ),
        "raw_observations_preserved": True,
        "ball_work": "unchanged, no training",
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    render(job, OUT / "night-player-tracking.mp4")
    files = [
        job / "manifest.json",
        job / "detections.jsonl",
        OUT / "comparison.json",
        OUT / "night-player-tracking.mp4",
        CHECK / "comparison.json",
        CHECK / "locked-candidate.json",
        ROOT / "configs/player-high-detail-night.json",
        ROOT / "src/football_vision/tracking/bytetrack.py",
        ROOT / "src/football_vision/evaluation/player_identity.py",
        ROOT / "outputs/dependencies/TrackEval/trackeval/metrics/identity.py",
        ROOT / "outputs/dependencies/TrackEval/trackeval/metrics/hota.py",
        ROOT / "outputs/dependencies/TrackEval/trackeval/metrics/clear.py",
    ]
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "sha256": {str(f.relative_to(ROOT)): sha256_file(f) for f in files},
                "trackeval_revision": subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(ROOT / "outputs/dependencies/TrackEval"),
                        "rev-parse",
                        "HEAD",
                    ],
                    text=True,
                ).strip(),
                "limits": "Local development evidence, not full-match/perfect/unseen-game performance. "
                "No GT used by tracker; no predicted boxes or increased confidence admitted.",
            },
            indent=2,
        )
    )
    print(str(OUT), flush=True)


if __name__ == "__main__":
    main()
