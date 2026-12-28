"""Render observed-only repair results, including both unchanged fresh time checks."""

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from render_player_reid_comparison import draw, records, text

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "offline-repair-preview-v2"
JOB = BASE / "offline-repair-preview-v1/night-repaired-job"
VIDEO = Path("data/local/117092.mp4")


def load(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    target = OUT / "player-offline-repair-comparison.mp4"
    if target.exists():
        raise ValueError("Preview already exists")
    segments = [
        (
            "EARLIER DEVELOPMENT / published night job",
            0,
            BASE / "identity-improved-v1/night-selected-job/detections.jsonl",
            JOB / "detections.jsonl",
        ),
        (
            "EXPOSED LATER CLIP / development improvement",
            4500,
            BASE / "recovery-reid-confirmation-v2/baseline/detections.jsonl",
            BASE / "bidirectional-v1/later/consensus-motion/detections.jsonl",
        ),
        (
            "REUSED DEVELOPMENT / earlier short-gap check; unchanged",
            5250,
            BASE / "tracklet-linking-confirmation-v1/baseline/detections.jsonl",
            BASE / "tracklet-linking-confirmation-v1/linked/detections.jsonl",
        ),
        (
            "NEW TWO-PASS TIME CHECK / rule abstains; unchanged",
            5750,
            BASE / "bidirectional-confirmation-v1/baseline/detections.jsonl",
            BASE / "bidirectional-confirmation-v1/linked/detections.jsonl",
        ),
    ]
    gt = np.loadtxt(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=",")
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    metrics = {}
    measured_checks = 0
    writer = cv2.VideoWriter(
        str(OUT / "comparison-source.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2560, 820)
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot open preview writer")
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        for label, start, before, after in segments:
            original, repaired = load(before), load(after)
            # Reproduce with the final hardened implementation, without any truth input.
            reverse = reverse_player_tracks(
                original, config.tracking, frame_rate=25, frames=list(range(start, start + 250))
            )
            consensus, _ = consensus_player_aliases(original, reverse)
            reproduced, _ = link_player_tracklets(
                consensus, TrackletLinkConfig(maximum_gap_seconds=0.8)
            )
            if reproduced != repaired:
                raise ValueError(f"Final implementation does not reproduce {start}")
            for a, b in zip(original, repaired, strict=True):
                for key in [
                    "bbox",
                    "confidence",
                    "frame_index",
                    "timestamp_seconds",
                    "label",
                    "detection_id",
                ]:
                    if getattr(a, key) != getattr(b, key):
                        raise ValueError("A measured observation changed")
                measured_checks += 1
            truth = {
                f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
                for f in range(start, start + 250)
            }
            report = {
                "baseline": evaluate_identities(
                    original,
                    truth,
                    list(range(start, start + 250)),
                    trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                ),
                "repaired": evaluate_identities(
                    repaired,
                    truth,
                    list(range(start, start + 250)),
                    trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                ),
            }
            metrics[str(start)] = report
            batches = [records(before), records(after)]
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise RuntimeError("Source seek failed")
            for frame_index in range(start, start + 250):
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame_index + 1:
                    raise RuntimeError("Source read is missing or misaligned")
                canvas = np.full((820, 2560, 3), (27, 26, 17), np.uint8)
                text(
                    canvas,
                    "FOOTBALL VISION / OFFLINE IDENTITY REPAIR / SAME-MATCH RESEARCH",
                    (25, 32),
                )
                text(canvas, label, (25, 65), colour=(103, 220, 249))
                for col, (key, title) in enumerate(
                    [
                        ("baseline", "CURRENT / forward ByteTrack"),
                        ("repaired", "OPTIONAL / two-pass consensus + guarded short-gap linking"),
                    ]
                ):
                    m = report[key]
                    text(canvas, title, (col * 1280 + 25, 100), size=0.65)
                    text(
                        canvas,
                        f"IDF1 {m['IDF1'] * 100:.2f}% | HOTA {m['HOTA'] * 100:.2f}% | switches {m['IDSW']}",
                        (col * 1280 + 25, 130),
                    )
                    canvas[150:786, col * 1280 : (col + 1) * 1280] = draw(
                        frame, batches[col][frame_index]
                    )
                text(
                    canvas,
                    f"Source {frame_index / 25:.2f}s | actual boxes only; colours = track IDs, not teams | offline, not live | fresh checks show no gain",
                    (25, 810),
                    size=0.55,
                )
                writer.write(canvas)
                if frame_index == start + 125:
                    cv2.imwrite(str(OUT / f"frame-{start}.jpg"), canvas)
    finally:
        writer.release()
        cap.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is required for chat/browser playback")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(OUT / "comparison-source.mp4"),
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    decoded = cv2.VideoCapture(str(target))
    frame_count = 0
    while decoded.read()[0]:
        frame_count += 1
    decoded.release()
    if frame_count != 1000:
        raise ValueError("Incomplete comparison video")
    (OUT / "comparison.json").write_text(json.dumps(metrics, indent=2))
    files = [
        target,
        OUT / "comparison.json",
        JOB / "detections.jsonl",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
        ROOT / "src/football_vision/tracking/bidirectional.py",
        ROOT / "src/football_vision/tracking/offline_player_repair.py",
        ROOT / "configs/player-high-detail-night.json",
    ]
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "decoded_frames": frame_count,
                "fps": 25,
                "observations_checked": measured_checks,
                "final_code_reproduces_all_four_outputs": True,
                "sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in files},
                "deployment": "Opt-in fixed-camera research; default tracker and all ball work unchanged.",
                "limits": "Two development gains, two unchanged fresh temporal checks. No unseen-match validation; not live or perfect.",
            },
            indent=2,
        )
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(str(target), flush=True)


if __name__ == "__main__":
    main()
