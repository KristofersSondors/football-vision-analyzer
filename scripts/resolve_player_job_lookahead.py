"""Non-destructive, opt-in one/two-second offline identity-buffer job export."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead


def export_job(job, output, seconds, *, fixed_camera=False):
    if not fixed_camera:
        raise ValueError("This research export requires explicit fixed-camera confirmation")
    job, output = Path(job).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Choose a new output directory; existing jobs are never replaced")
    manifest = json.loads((job / "manifest.json").read_text())
    if (
        manifest["status"] != "succeeded"
        or manifest["configuration"]["tracking"]["backend"] != "bytetrack"
    ):
        raise ValueError("This research resolver requires a completed plain-ByteTrack source job")
    if manifest["configuration"]["processing"]["every_n_frames"] != 1:
        raise ValueError("Only contiguous source-frame analysis is supported")
    rows = [
        Detection.from_dict(json.loads(line))
        for line in (job / "detections.jsonl").read_text().splitlines()
    ]
    frames = list(range(manifest["counters"]["processed_frames"]))
    result, audit = resolve_fragment_lookahead(
        rows,
        frames=frames,
        frame_rate=manifest["video"]["fps"],
        config=LookaheadConfig(seconds=seconds, maximum_missing_seconds=0.8),
        scene_cut_frames=tuple(manifest.get("summaries", {}).get("scene_cut_frames", [])),
    )
    output.mkdir(parents=True)
    (output / "source-manifest.json").write_bytes((job / "manifest.json").read_bytes())
    (output / "detections-forward-only.jsonl").write_bytes((job / "detections.jsonl").read_bytes())
    (output / "detections.jsonl").write_text(
        "".join(json.dumps(d.to_dict()) + "\n" for d in result)
    )
    audit.update(
        fixed_camera_confirmed=True,
        source_job=str(job),
        source_predictions_sha256=sha256_file(job / "detections.jsonl"),
        source_manifest_sha256=sha256_file(job / "manifest.json"),
        source_rows_preserved=True,
        research_only=True,
        default_changed=False,
    )
    (output / "lookahead-audit.json").write_text(json.dumps(audit, indent=2))
    # No stale source video or ID-keyed team summary is presented as a new render.
    (output / "source-team-role-summaries.json").write_text(
        json.dumps(manifest.get("summaries", {}), indent=2)
    )
    manifest.update(
        job_id=output.name,
        created_at=datetime.now(UTC).isoformat(),
        summaries={"lookahead": audit},
        outputs={
            "detections": str(output / "detections.jsonl"),
            "source_predictions": str(output / "detections-forward-only.jsonl"),
            "lookahead_audit": str(output / "lookahead-audit.json"),
        },
    )
    manifest["configuration"]["render"]["enabled"] = False
    manifest["configuration"]["experimental_lookahead_seconds"] = seconds
    manifest["counters"]["unique_tracks"] = len(
        {d.track_id for d in result if d.track_id is not None}
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, choices=[1, 2], default=1)
    parser.add_argument("--fixed-camera", action="store_true")
    args = parser.parse_args()
    print(export_job(args.job, args.output, args.seconds, fixed_camera=args.fixed_camera))
