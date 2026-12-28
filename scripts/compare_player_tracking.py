"""Controlled player-association replay: same detector boxes, no model training."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.classification.identity import ReciprocalTeamSwapResolver
from football_vision.classification.kit_prototypes import PrototypeKitClassifier
from football_vision.common.config import TeamClassificationConfig, TrackingConfig
from football_vision.common.schemas import Detection
from football_vision.pipeline import _finalize_detections, sha256_file
from football_vision.tracking.player_appearance import AppearanceByteTrackAdapter, shirt_descriptor

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/jobs/20260903T181431Z-3e8041c9bd"
OUT = ROOT / "outputs/player-tracking/highview-appearance-v6"


def summary(rows):
    people = [
        r
        for r in rows
        if r["label"] != "ball"
        and r.get("field_filter_accepted", True)
        and r.get("participant_status") != "off_field"
    ]
    return {
        "participant_observations": len(people),
        "unique_ids": len({r["track_id"] for r in people if r["track_id"] is not None}),
        "untracked": sum(r["track_id"] is None for r in people),
        "unknown_team_player_observations": sum(
            r["role"] == "player" and r["team_label"] == "unknown" for r in people
        ),
        "roles": dict(Counter(r["role"] for r in people)),
    }


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    rows = [json.loads(line) for line in (BASE / "detections.jsonl").read_text().splitlines()]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["frame_index"]].append(Detection.from_dict(row))
    pitch_path = ROOT / "outputs/pitch-replay/highview-camera-map-v2.json"
    pitch = json.loads(pitch_path.read_text())
    if pitch["source_sha256"] != manifest["source_sha256"] or pitch["job"] != BASE.name:
        raise ValueError("Pitch map does not match the source")
    maps = {int(k): np.asarray(v) for k, v in pitch["maps"].items()}
    geometry_rejections = 0
    cap = cv2.VideoCapture(manifest["video"]["path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
    ok, seed_frame = cap.read()
    if not ok:
        raise RuntimeError("Missing seed frame")
    # Explicit assistant-identified kit examples. IDs select crops only at frame 6;
    # no player IDs or later labels are copied into candidate association.
    seeds = [
        ("Tottenham", "player", [0, 4, 8, 10]),
        ("Watford", "player", [2, 3, 9, 14]),
        ("Tottenham", "goalkeeper", [17]),
        ("unknown", "referee", [1]),
    ]
    by_id = {d.track_id: d for d in grouped[6]}
    prototypes = []
    for team, role, ids in seeds:
        descriptors = [shirt_descriptor(seed_frame, by_id[i]) for i in ids]
        if any(d is None for d in descriptors):
            raise ValueError(f"Invalid seed crop for {role}")
        prototypes.append(
            {
                "team": team,
                "role": role,
                "descriptor": np.mean(descriptors, axis=0).tolist(),
                "seed_detection_ids": [by_id[i].detection_id for i in ids],
            }
        )
    profile = OUT / "kit-profile.json"
    profile.write_text(
        json.dumps(
            {
                "prototypes": prototypes,
                "reference_frame": 6,
                "provenance": "assistant-identified match-specific kit crops; "
                "not independent human ground truth",
            },
            indent=2,
        )
    )
    classifier = PrototypeKitClassifier(
        TeamClassificationConfig(
            backend="kit-prototypes",
            appearance_profile_path=str(profile),
            light_team_label="Tottenham",
            green_team_label="Watford",
            lock_after_observations=8,
        )
    )
    tracker = AppearanceByteTrackAdapter(
        TrackingConfig(
            backend="bytetrack-appearance",
            track_rejected_people=False,
            lost_track_buffer=25,
            track_activation_threshold=0.2,
            high_confidence_threshold=0.3,
            minimum_iou_threshold=0.08,
            minimum_consecutive_frames=2,
        ),
        frame_rate=manifest["video"]["fps"],
    )
    identity_resolver = ReciprocalTeamSwapResolver(classifier._config)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    output_rows = []
    try:
        for index in sorted(grouped):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Frame {index} did not decode")
            people = [
                replace(
                    d,
                    track_id=None,
                    raw_track_id=None,
                    team_label="unknown",
                    team_confidence=0,
                    team_conflict=False,
                    role="player",
                    role_confidence=0,
                )
                for d in grouped[index]
                if d.label != "ball"
            ]
            gated = []
            rejected = []
            for d in people:
                matrix = maps.get(index)
                if matrix is not None and d.field_filter_accepted:
                    b = d.bbox
                    foot = matrix @ np.array([(b.x1 + b.x2) / 2, b.y2, 1])
                    if abs(foot[2]) > 1e-9:
                        x, y = foot[:2] / foot[2]
                        if not (-0.75 <= x <= 105.75 and -0.75 <= y <= 68.75):
                            d = replace(
                                d, participant_status="off_field", field_filter_accepted=False
                            )
                            geometry_rejections += 1
                if d.field_filter_accepted and d.participant_status != "off_field":
                    gated.append(d)
                else:
                    rejected.append(d)
            tracked = tracker.update(
                gated, timestamp_seconds=index / manifest["video"]["fps"], frame=frame
            )
            identity_resolver.observe(
                tracked, {d.detection_id: classifier.measure(frame, d) for d in tracked}
            )
            classified = classifier.classify(frame, tracked)
            output_rows.extend(d.to_dict() for d in classified)
            output_rows.extend(d.to_dict() for d in rejected)
            output_rows.extend(d.to_dict() for d in grouped[index] if d.label == "ball")
    finally:
        cap.release()
    detections = OUT / "detections.jsonl"
    detections.write_text("".join(json.dumps(r) + "\n" for r in output_rows))
    identity_resolver.finalize()
    _finalize_detections(
        detections,
        identity_resolver.repair_team_assignments(classifier.final_track_assignments()),
        classifier.final_role_assignments(),
        ball_label="ball",
        track_id_resolver=identity_resolver.resolve,
    )
    enhanced = [json.loads(line) for line in detections.read_text().splitlines()]
    report = {
        "baseline": summary(rows),
        "candidate": summary(enhanced),
        "motion_updates": tracker.motion_updates,
        "motion_resets": tracker.motion_resets,
        "identity_repair": identity_resolver.diagnostics(),
        "geometry_rejected_observations": geometry_rejections,
        "pitch_map_sha256": sha256_file(pitch_path),
        "source_detections_sha256": sha256_file(BASE / "detections.jsonl"),
        "limits": "Same detector boxes, short development clip and assistant kit seeds. "
        "Counts are diagnostics, not ID accuracy or detection recall. "
        "No ball changes, default promotion, or independent test claim.",
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    manifest["job_id"] = OUT.name
    manifest["configuration"]["tracker_runtime_name"] = tracker.name
    manifest["configuration"]["classification_runtime_name"] = classifier.name
    manifest["outputs"] = {"detections": str(detections)}
    manifest["summaries"] = {"player_comparison": report}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
