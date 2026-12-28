"""Verify and spot-render one manually downloaded MOT clip; never open the sealed match."""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from acquire_player_identity_corpus import OUT, git_blob_sha1

from football_vision.training.integrity import sha256_file


def validate_labels(data, *, frame_count, width, height):
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if data.shape[1] < 6 or not np.isfinite(data[:, :6]).all():
        raise ValueError("Invalid finite MOT columns")
    if (data[:, :2] < 0).any() or (data[:, :2] != np.floor(data[:, :2])).any():
        raise ValueError("Frames/identities must be nonnegative integers")
    if len(np.unique(data[:, :2], axis=0)) != len(data):
        raise ValueError("Duplicate frame/identity")
    if (data[:, 4:6] <= 0).any():
        raise ValueError("Nonpositive player box")
    if (
        (data[:, 2:4] < 0).any()
        or (data[:, 2] + data[:, 4] > width + 1).any()
        or (data[:, 3] + data[:, 5] > height + 1).any()
    ):
        raise ValueError("Player box outside paired video coordinate system")
    frames, counts = np.unique(data[:, 0].astype(int), return_counts=True)
    if not np.array_equal(frames, np.arange(frame_count)):
        raise ValueError("Label/video frame range mismatch; do not guess a timing offset")
    return {
        "observations": len(data),
        "identities": len(np.unique(data[:, 1])),
        "frames": len(frames),
        "observations_per_frame_range": [int(counts.min()), int(counts.max())],
        "median_height_pixels": float(np.median(data[:, 5])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, choices=["118575", "118576"])
    parser.add_argument("--downloads", type=Path, default=Path("data/local"))
    parser.add_argument(
        "--approve-spotchecks",
        action="store_true",
        help="Only after inspecting the generated GT alignment images",
    )
    args = parser.parse_args()
    match = args.match
    folder = OUT / match
    preview = folder / "alignment"
    labels = folder / f"{match}.txt"
    video = folder / f"{match}.mp4"
    if args.approve_spotchecks:
        receipt = json.loads((preview / "manifest.json").read_text())
        if receipt["video_sha256"] != sha256_file(video) or receipt["labels_sha256"] != sha256_file(
            labels
        ):
            raise ValueError("Source changed since alignment rendering")
        for name, checksum in receipt["alignment_image_sha256"].items():
            if sha256_file(preview / name) != checksum:
                raise ValueError("Alignment preview changed")
        with (preview / "visual-review.json").open("x") as stream:
            json.dump(
                {
                    "reviewed_at": datetime.now(UTC).isoformat(),
                    "reviewer": "assistant visual spot-check",
                    "status": "sampled_alignment_accepted",
                    "source_manifest_sha256": sha256_file(preview / "manifest.json"),
                    "limits": "Three sampled frames and selected native player crops; not an exhaustive GT audit.",
                },
                stream,
                indent=2,
            )
        print("Sampled alignment approval recorded; existing training pools remain unchanged.")
        return
    metadata = json.loads((OUT / "canonical-file-metadata.json").read_text())
    plan = json.loads((OUT / "locked-acquisition-plan.json").read_text())
    expected = metadata[f"mot/clips/{match}.mp4"]["size"]
    if git_blob_sha1(labels.read_bytes()) != metadata[f"mot/{match}.txt"]["oid"]:
        raise ValueError("Labels differ from canonical publisher Git blob")
    source = args.downloads.resolve() / f"{match}.mp4"
    if not video.exists():
        if not source.is_file() or source.stat().st_size != expected:
            raise FileNotFoundError(
                f"Need the paired {match}.mp4 ({expected} bytes) in {args.downloads}"
            )
        shutil.copy2(source, video)
    if video.stat().st_size != expected:
        raise ValueError("Imported video byte size mismatch")
    preview.mkdir(exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(3)), int(cap.get(4))
    frame_count, fps = int(cap.get(7)), cap.get(5)
    if not cap.isOpened() or fps != 25:
        cap.release()
        raise ValueError("Unexpected paired-clip video format")
    data = np.loadtxt(labels, delimiter=",")
    stats = validate_labels(data, frame_count=frame_count, width=width, height=height)
    overviews, tiles = [], []
    sample_frames = [0, frame_count // 2, frame_count - 1]
    try:
        for frame in sample_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Could not decode aligned sample frame")
            annotated = image.copy()
            rows = data[data[:, 0] == frame]
            for _, identity, x, y, w, h, *_ in rows:
                cv2.rectangle(
                    annotated, (round(x), round(y)), (round(x + w), round(y + h)), (255, 255, 0), 2
                )
                cv2.putText(
                    annotated,
                    str(int(identity)),
                    (round(x), max(12, round(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    1,
                )
            overview = cv2.resize(annotated, (1600, round(height * 1600 / width)))
            banner = np.full((32, overview.shape[1], 3), 22, np.uint8)
            cv2.putText(
                banner,
                f"Publisher GT alignment / match {match} / frame {frame} - NOT model output",
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (240, 240, 240),
                1,
            )
            overviews.append(np.vstack([banner, overview]))
            for identity in [1, 5, 9, 13, 17, 22]:
                row = rows[rows[:, 1] == identity][0]
                x, y, w, h = row[2:6]
                left, top = max(0, int(x) - 8), max(0, int(y) - 8)
                right, bottom = min(width, int(x + w) + 9), min(height, int(y + h) + 9)
                crop = annotated[top:bottom, left:right]
                scale = min(160 / crop.shape[1], 168 / crop.shape[0])
                resized = cv2.resize(
                    crop,
                    (round(crop.shape[1] * scale), round(crop.shape[0] * scale)),
                    interpolation=cv2.INTER_NEAREST,
                )
                tile = np.full((200, 180, 3), 22, np.uint8)
                tile[28 : 28 + resized.shape[0], : resized.shape[1]] = resized
                cv2.putText(
                    tile,
                    f"f{frame} / ID {identity}",
                    (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (240, 240, 240),
                    1,
                )
                tiles.append(tile)
    finally:
        cap.release()
    images = {
        "overview.jpg": np.vstack(overviews),
        "native-players.jpg": np.vstack(
            [np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]
        ),
    }
    for name, pixels in images.items():
        if not cv2.imwrite(str(preview / name), pixels):
            raise RuntimeError("Cannot write alignment diagnostic")
    (preview / "manifest.json").write_text(
        json.dumps(
            {
                "match_id": match,
                "split": plan["matches"][match]["split"],
                "video": str(video),
                "labels": str(labels),
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": frame_count,
                **stats,
                "video_sha256": sha256_file(video),
                "labels_sha256": sha256_file(labels),
                "canonical_label_git_blob_verified": True,
                "publisher_video_sha256_verified": False,
                "sample_frames": sample_frames,
                "alignment_status": "pending_visual_spotcheck",
                "alignment_image_sha256": {name: sha256_file(preview / name) for name in images},
                "training_admitted": False,
                "original_downloads_preserved": True,
            },
            indent=2,
        )
    )
    print(json.dumps({"match": match, **stats, "alignment_preview": str(preview)}, indent=2))


if __name__ == "__main__":
    main()
