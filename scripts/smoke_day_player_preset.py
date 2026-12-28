"""Exercise the new camera-specific preset through the real analysis pipeline."""

import json
from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/day-preset-smoke-v1"


def main():
    OUT.mkdir(exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    config = replace(
        config, output_root=str(OUT), processing=replace(config.processing, max_frames=12)
    )
    job = run_analysis(
        ROOT / "data/external/player-identities/soccertrack-multimatch-v1/118575/118575.mp4", config
    )
    manifest = json.loads((job / "manifest.json").read_text())
    if manifest["status"] != "succeeded" or manifest["counters"]["processed_frames"] != 12:
        raise ValueError("Real pipeline did not complete all twelve frames")
    raw = {
        d["detection_id"]: d
        for line in (job / "raw-detections.jsonl").read_text().splitlines()
        for d in json.loads(line)["detections"]
    }
    rows = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    for row in rows:
        source = raw[row["detection_id"]]
        if any(
            row[k] != source[k] for k in ["bbox", "confidence", "frame_index", "timestamp_seconds"]
        ):
            raise ValueError("Pipeline altered a measured source position, score or time")
        if row["label"] != "player" or (
            not row["field_filter_accepted"] and row["track_id"] is not None
        ):
            raise ValueError("Unexpected ball or tracked rejected person")
    capture = cv2.VideoCapture(str(job / "annotated.mp4"))
    count = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if count == 5:
                cv2.imwrite(str(OUT / "encoded-frame-5.jpg"), image)
            count += 1
    finally:
        capture.release()
    if count != 12:
        raise ValueError("Pipeline render cannot be fully decoded")
    (OUT / "verification.json").write_text(
        json.dumps(
            {
                "job": str(job),
                "pipeline_status": manifest["status"],
                "decoded_frames": count,
                "source_aligned_observations": len(rows),
                "normal_config_changed": False,
                "preset_sha256": sha256_file(ROOT / "configs/player-high-detail-day-118575.json"),
                "video_sha256": sha256_file(job / "annotated.mp4"),
                "limits": "Twelve-frame real pipeline smoke check, not another accuracy experiment.",
            },
            indent=2,
        )
    )
    print(job, flush=True)


if __name__ == "__main__":
    main()
