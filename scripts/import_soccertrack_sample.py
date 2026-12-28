"""Copy and audit the user-downloaded SoccerTrack 117092 MOT sample.

This does not modify training registries or turn missing ball labels into negatives.
"""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = "a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44"
    video_hash = sha256_file(args.video)
    if video_hash != expected:
        raise ValueError("Video checksum differs from the publisher's file page")
    labels_hash = sha256_file(args.labels)
    rows = np.loadtxt(args.labels, delimiter=",")
    if rows.ndim != 2 or rows.shape[1] != 10 or not np.isfinite(rows).all():
        raise ValueError("Invalid MOT label rows")
    if not np.equal(rows[:, :2], np.floor(rows[:, :2])).all():
        raise ValueError("Non-integer frame or identity")
    frames, counts = np.unique(rows[:, 0].astype(int), return_counts=True)
    if not np.array_equal(frames, np.arange(6000)) or not (counts == 22).all():
        raise ValueError("Expected 6000 zero-based frames with 22 labels per frame")
    if len(np.unique(rows[:, :2], axis=0)) != len(rows) or (rows[:, 4:6] <= 0).any():
        raise ValueError("Duplicate frame/identity or nonpositive box size")
    identities = np.unique(rows[:, 1].astype(int))
    if len(identities) != 22:
        raise ValueError("Expected 22 player identities")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError("Cannot decode video")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or frame_count != 6000 or abs(fps - 25) > 0.01:
        raise ValueError("Invalid video dimensions, frame count or frame rate")
    outside = (
        (rows[:, 2] < 0)
        | (rows[:, 3] < 0)
        | (rows[:, 2] + rows[:, 4] > width)
        | (rows[:, 3] + rows[:, 5] > height)
    )
    panels = []
    for frame_index in (0, 1500, 3000, 5999):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode sample frame {frame_index}")
        for row in rows[rows[:, 0] == frame_index]:
            x, y, w, h = row[2:6]
            cv2.rectangle(
                frame, (round(x), round(y)), (round(x + w), round(y + h)), (0, 220, 255), 3
            )
            cv2.putText(
                frame,
                str(int(row[1])),
                (round(x), round(y) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
            )
        frame = cv2.resize(frame, (1280, round(height * 1280 / width)))
        cv2.putText(
            frame,
            f"Publisher labels - frame {frame_index} (not model predictions)",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        panels.append(frame)
    capture.release()
    args.output.mkdir(parents=True, exist_ok=False)
    for source, name, checksum in (
        (args.video, "117092.mp4", video_hash),
        (args.labels, "117092.txt", labels_hash),
    ):
        destination = args.output / name
        shutil.copy2(source, destination)
        if sha256_file(destination) != checksum:
            raise ValueError(f"Copied file checksum mismatch: {name}")
    if not cv2.imwrite(str(args.output / "label-alignment.jpg"), np.vstack(panels)):
        raise ValueError("Could not save alignment preview")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "source": "https://huggingface.co/datasets/atomscott/soccertrack-v2",
        "observed_repository_revision": "eae5179377d3b189d9f15c6b4c3a6a6c41a63eaa",
        "mot_revision": "975d9b4622165f84813c6e8234923fb2ef62135d",
        "license": "CC-BY-4.0; attribute SoccerTrack v2 / Atom Scott et al. (2025)",
        "paper": "https://arxiv.org/abs/2508.01802",
        "match_id": "117092",
        "publisher_split": "train",
        "local_status": "staged_for_development_not_added_to_training",
        "video_sha256": video_hash,
        "video_matches_publisher_sha256": True,
        "labels_sha256": labels_hash,
        "labels_publisher_hash_verified": False,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_count,
        "duration_seconds": frame_count / fps,
        "label_rows": len(rows),
        "identities": identities.tolist(),
        "boxes_outside_image": int(outside.sum()),
        "frame_index_origin": 0,
        "sampled_decodable_frames": [0, 1500, 3000, 5999],
        "full_video_decode_verified": False,
        "ball_annotations_present": False,
        "limitations": [
            "MOT labels cover players and goalkeepers, not ball or referees.",
            "No team/role mapping in the ten-column MOT rows.",
            "Boxes belong to this four-minute clip, not the full-match panorama.",
            "Full-half ball NPZ timing cannot be assumed to align to this clip.",
            "Publisher training split: not an independent final test benchmark.",
        ],
    }
    (args.output / "import-manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
