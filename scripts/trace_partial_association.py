"""Read-only observation replay to explain why the recovered body ball is not associated."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from check_partial_contact_with_people import PEOPLE, RecordedBall, RecordedPeople

from football_vision.common.config import load_config
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.pipeline import run_analysis
from football_vision.tracking import BallTracker
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/diagnostics/partial-association-20261026-v1"


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    experiment = ROOT / "outputs/experiments/partial-normalized-video-20261026-v1/report.json"
    report = read_json(experiment)
    job = Path(report["candidate_job"])
    if sha256_file(job / "manifest.json") != report["candidate_manifest_sha256"]:
        raise ValueError("Actual video result changed")
    ball = RecordedBall(job)
    config = load_config(ROOT / "configs/ball-partial-contact-research-v2.json")
    config = replace(config, output_root=str(OUT / "jobs"), processing=replace(config.processing, max_frames=232),
        tracking=replace(config.tracking, enabled=False), classification=replace(config.classification, enabled=False),
        global_analysis=replace(config.global_analysis, enabled=False), render=replace(config.render, enabled=False))
    original = BallTracker.update
    trace = []
    def traced(self, detections, **kwargs):
        target = abs(kwargs["timestamp_seconds"] - 9.2) < .001
        if target:
            entry = {"timestamp": kwargs["timestamp_seconds"], "state_before": repr(self._state),
                "pending_before": repr(self._pending), "candidates": [d.to_dict() for d in detections],
                "allowed_start_ids": sorted(kwargs.get("allowed_start_ids") or []),
                "allowed_tracking_ids": sorted(kwargs.get("allowed_tracking_ids") or []),
                "valid_candidate_ids": [d.detection_id for d in self._valid_candidates(detections,
                    kwargs.get("participant_detections", []), kwargs["timestamp_seconds"])]}
        result = original(self, detections, **kwargs)
        if target:
            entry.update(state_after=repr(self._state), pending_after=repr(self._pending), outputs=[d.to_dict() for d in result])
            trace.append(entry)
        return result
    with patch.object(CorroboratedDetailDetector, "from_config", return_value=ball), patch.object(BallTracker, "update", traced):
        result = run_analysis(ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4", config,
                              detector=RecordedPeople(PEOPLE / "detections.jsonl"))
    _write_json_atomic(OUT / "trace.json", {"trace": trace, "replay_job": str(result),
        "method": "Actual recorded native observations and recorded person boxes, current field/association code. No parameter relaxation or label edits."})
    print(trace, flush=True)


if __name__ == "__main__":
    main()
