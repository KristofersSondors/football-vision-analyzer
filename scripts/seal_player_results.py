"""Bind final replay data and honest development reports without editing source jobs."""

import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from football_vision.common.config import TeamClassificationConfig, TrackingConfig
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/player-tracking/highview-appearance-v6"
OUT = ROOT / "outputs/player-tracking/deliverables-v1"


def main():
    target = OUT / "highview-selected-job"
    target.mkdir(exist_ok=False)
    shutil.copy2(SOURCE / "detections.jsonl", target / "detections.jsonl")
    state = json.loads((SOURCE / "manifest.json").read_text())
    rows = [json.loads(line) for line in (target / "detections.jsonl").read_text().splitlines()]
    people = [
        r
        for r in rows
        if r["label"] != "ball"
        and r["field_filter_accepted"]
        and r["participant_status"] != "off_field"
    ]
    state["job_id"] = target.name
    state["configuration"]["tracking"] = asdict(
        TrackingConfig(
            backend="bytetrack-appearance",
            track_rejected_people=False,
            lost_track_buffer=25,
            track_activation_threshold=0.2,
            high_confidence_threshold=0.3,
            minimum_iou_threshold=0.08,
            minimum_consecutive_frames=2,
        )
    )
    state["configuration"]["classification"] = asdict(
        TeamClassificationConfig(
            backend="kit-prototypes",
            appearance_profile_path=str(SOURCE / "kit-profile.json"),
            light_team_label="Tottenham",
            green_team_label="Watford",
            lock_after_observations=8,
        )
    )
    state["configuration"]["role_classification"] = {"enabled": False}
    state["configuration"]["camera_motion_scope"] = "player-association"
    state["configuration"]["field_filter_runtime_name"] = "source-filter-plus-short-camera-map"
    state["counters"] = {
        "processed_frames": 250,
        "participant_observations": len(people),
        "unique_player_track_ids": len(
            {r["track_id"] for r in people if r["track_id"] is not None}
        ),
    }
    state["outputs"] = {"detections": str(target / "detections.jsonl")}
    state["source_candidate"] = str(SOURCE)
    state["source_candidate_sha256"] = sha256_file(SOURCE / "detections.jsonl")
    state["warnings"] = [
        "Match-specific assistant-calibrated kit prototypes, not a general role model.",
        "Short approximate pitch mapping excludes off-field observations; not surveyed truth.",
        "Cross-team repair is retrospective. Same-team ID switches remain unresolved.",
        "Ball records are unchanged from the older source job; no ball improvement is claimed.",
    ]
    state["summaries"]["role_counts"] = dict(Counter(r["role"] for r in people))
    (target / "manifest.json").write_text(json.dumps(state, indent=2))
    mapping = json.loads((ROOT / "outputs/pitch-replay/highview-player-v6-map.json").read_text())
    mapping["source_mapping_sha256"] = sha256_file(
        ROOT / "outputs/pitch-replay/highview-player-v6-map.json"
    )
    mapping["job"] = target.name
    (OUT / "highview-selected-map.json").write_text(json.dumps(mapping, indent=2))
    files = [
        SOURCE / "comparison.json",
        OUT / "night-selected-job/evaluation.json",
        ROOT / "outputs/player-tracking/night-detail-gated-v1/comparison.json",
        ROOT / "outputs/player-tracking/night-association-variants-v1/comparison.json",
        target / "detections.jsonl",
        target / "manifest.json",
        OUT / "highview-selected-map.json",
        OUT / "highview-player-tracking.mp4",
        OUT / "night-player-tracking.mp4",
        SOURCE / "kit-profile.json",
        ROOT / "src/football_vision/tracking/player_appearance.py",
        ROOT / "src/football_vision/classification/kit_prototypes.py",
        ROOT / "configs/player-high-detail-night.json",
    ]
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "artifacts_sha256": {str(f.relative_to(ROOT)): sha256_file(f) for f in files},
                "limits": "Development evidence only, not full-match/unseen accuracy. "
                "Selected night setup uses standard ByteTrack because camera/shirt "
                "and fusion experiments increased ID changes. Ball training paused; "
                "no default checkpoint, frozen training/validation or final test changed.",
            },
            indent=2,
        )
    )
    print(str(target), flush=True)


if __name__ == "__main__":
    main()
