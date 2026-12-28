"""Non-destructive, opt-in job export for fixed-camera offline identity repair."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import Detection

from .bidirectional import consensus_player_aliases, reverse_player_tracks
from .tracklet_linking import TrackletLinkConfig, link_player_tracklets


def repair_player_job(job: Path, output: Path, *, fixed_camera: bool = False) -> Path:
    """Export a new job; never overwrite source predictions, labels, or model weights.

    Only fixed-camera excerpts have been evaluated. The explicit opt-in does not
    certify arbitrary footage or automatically detect whether its camera moves.
    """
    if not fixed_camera:
        raise ValueError("This research repair requires explicit fixed-camera confirmation")
    job, output = Path(job).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("The output already exists; choose a new folder")
    original_manifest = (job / "manifest.json").read_bytes()
    original_data = (job / "detections.jsonl").read_bytes()
    state = json.loads(original_manifest)
    if state.get("status") != "succeeded":
        raise ValueError("Only completed source jobs can be repaired")
    rows = [
        Detection.from_dict(json.loads(line)) for line in original_data.decode("utf-8").splitlines()
    ]
    tracking_raw = dict(state["configuration"]["tracking"])
    if tracking_raw.get("backend", "bytetrack") != "bytetrack":
        raise ValueError("This repair was evaluated with plain ByteTrack source jobs only")
    tracking = TrackingConfig(**tracking_raw)
    step = state["configuration"]["processing"]["every_n_frames"]
    count = state["counters"]["processed_frames"]
    if type(step) is not int or step < 1 or type(count) is not int or count < 1:
        raise ValueError("The source needs valid sampling and processed-frame counts")
    frames = list(range(0, count * step, step))
    cuts = tuple(state.get("summaries", {}).get("scene_cut_frames", []))
    reverse = reverse_player_tracks(
        rows, tracking, frame_rate=state["video"]["fps"], frames=frames, scene_cut_frames=cuts
    )
    consensus, consensus_audit = consensus_player_aliases(rows, reverse, scene_cut_frames=cuts)
    repaired, motion_audit = link_player_tracklets(
        consensus,
        TrackletLinkConfig(maximum_gap_seconds=0.8),
        processed_frame_step=step,
        scene_cut_frames=cuts,
    )
    # Prove identity-only transformation, including ball and rejected participants.
    from dataclasses import replace

    for before, after in zip(rows, repaired, strict=True):
        if replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id) != before:
            raise ValueError("Repair changed an observation rather than just its identity")
    output.mkdir(parents=True, exist_ok=False)
    (output / "source-manifest.json").write_bytes(original_manifest)
    (output / "detections-forward-only.jsonl").write_bytes(original_data)
    (output / "detections.jsonl").write_text(
        "".join(json.dumps(row.to_dict()) + "\n" for row in repaired), encoding="utf-8"
    )
    audit = {
        "consensus": consensus_audit,
        "motion": motion_audit,
        "source_detections_sha256": hashlib.sha256(original_data).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(original_manifest).hexdigest(),
        "source_job": str(job),
        "fixed_camera_confirmed": True,
        "measurements_preserved": True,
        "ball_observations_unchanged": True,
        "limits": "Offline measured-only aliases, not roster identity or a moving-camera validation.",
    }
    (output / "player-identity-repair.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    state["job_id"] = output.name
    state["created_at"] = datetime.now(UTC).isoformat()
    state["configuration"]["render"]["enabled"] = False
    state["outputs"] = {
        "detections": str(output / "detections.jsonl"),
        "forward_only_detections": str(output / "detections-forward-only.jsonl"),
        "player_identity_repair": str(output / "player-identity-repair.json"),
    }
    state["counters"]["unique_tracks"] = len(
        {r.track_id for r in repaired if r.track_id is not None}
    )
    summaries = state.setdefault("summaries", {})
    archived = {
        key: summaries.pop(key)
        for key in ["final_team_assignments", "role_assignments", "identity_repair"]
        if key in summaries
    }
    summaries["source_track_level_summaries"] = archived
    summaries["offline_player_identity_repair"] = audit
    state.setdefault("warnings", []).extend(
        [
            "Fixed-camera offline identity repair uses later measured observations; not available live.",
            (
                "Original detections and source manifest preserved separately. Team/role observations unchanged; "
                "source per-track assignment summaries archived because they refer to pre-repair IDs."
            ),
            "No old annotated video is reused. Render this new job to see its repaired identities.",
        ]
    )
    (output / "manifest.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return output
