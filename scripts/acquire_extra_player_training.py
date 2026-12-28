"""Acquire one additional public publisher training clip, never the final reserve."""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import cv2
import gdown
import numpy as np
from acquire_player_identity_corpus import git_blob_sha1
from import_player_identity_clip import validate_labels

from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
OUT = ORIGINAL.parent / "soccertrack-extra-training-v1"
MATCH = "128058"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    OUT.mkdir(exist_ok=False)
    metadata = json.loads((ORIGINAL / "canonical-file-metadata.json").read_text())
    license_file = ORIGINAL / "LICENSE-DATA.txt"
    if "CC BY 4.0" not in license_file.read_text():
        raise ValueError("Unexpected publisher data license")
    shutil.copy2(license_file, OUT / license_file.name)
    write_json(
        OUT / "locked-acquisition-plan.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "match": MATCH,
            "local_split": "train",
            "publisher_split": "train",
            "split_locked_before_pixels_or_labels": True,
            "validation_match_unchanged": "118575",
            "sealed_final_match_unchanged": "118577; not accessed",
            "revision": "325bd4c57ee8e135ab652f3921d274526ada496b",
            "source": "https://atomscott.github.io/SoccerTrack-v2/",
            "public_mirror": "https://drive.google.com/drive/folders/1_o78gcL4j0xHxbRjSR1Evs4VLXCr2ncD",
            "license": "CC-BY-4.0",
            "attribution": "Atom Scott et al., SoccerTrack v2 (2025), arXiv:2508.01802",
            "license_sha256": sha256_file(license_file),
            "files": {
                "video": {
                    "id": "1FKMTN9C_4oIg4cQsV_P4E-oPncffvzIZ",
                    **metadata[f"mot/clips/{MATCH}.mp4"],
                },
                "labels": {
                    "id": "1xUZNIwhGG5lVK-vwmn7a_T622gmGc6n1",
                    **metadata[f"mot/{MATCH}.txt"],
                },
            },
            "script_sha256": sha256_file(Path(__file__)),
            "limits": "Publisher 4-minute MOT clip, not the full-match GSR video. "
            "22 players including keepers; no ball or referee identity labels. "
            "Match-qualified identity keys do not prove real-person disjointness. "
            "Download and spot-check only; no existing pool or split mutation.",
        },
    )


def plan():
    record = json.loads((OUT / "locked-acquisition-plan.json").read_text())
    if record["script_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Acquisition code changed after lock")
    return record


def acquire(record):
    folder = OUT / MATCH
    folder.mkdir(exist_ok=True)
    for kind, extension in [("labels", "txt"), ("video", "mp4")]:
        spec = record["files"][kind]
        target = folder / f"{MATCH}.{extension}"
        if not target.exists():
            result = gdown.download(
                id=spec["id"], output=str(target), quiet=True, use_cookies=False
            )
            if result is None:
                raise RuntimeError(f"Public download unavailable: {kind}; request manual download")
        if target.stat().st_size != spec["size"]:
            raise ValueError(f"Wrong release/partial file: {target}")
        if kind == "labels" and git_blob_sha1(target.read_bytes()) != spec["oid"]:
            raise ValueError("Publisher label Git blob differs")
        print(f"Verified {MATCH} {kind}: {target.stat().st_size} bytes", flush=True)


def align(record):
    folder = OUT / MATCH
    video, labels = folder / f"{MATCH}.mp4", folder / f"{MATCH}.txt"
    if (
        video.stat().st_size != record["files"]["video"]["size"]
        or git_blob_sha1(labels.read_bytes()) != record["files"]["labels"]["oid"]
    ):
        raise ValueError("Source differs from pinned acquisition")
    target = folder / "alignment"
    target.mkdir(exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    width, height, count, fps = int(cap.get(3)), int(cap.get(4)), int(cap.get(7)), cap.get(5)
    if not cap.isOpened() or fps != 25 or count != 5981:
        raise ValueError("Wrong MOT clip pairing")
    data = np.loadtxt(labels, delimiter=",")
    stats = validate_labels(data, frame_count=count, width=width, height=height)
    if stats["observations_per_frame_range"] != [22, 22]:
        raise ValueError("Expected 22 labelled players per source frame")
    overviews, tiles = [], []
    frames = [0, count // 2, count - 1]
    try:
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Source frame seek mismatch")
            rows = data[data[:, 0] == frame]
            annotated = image.copy()
            for _, identity, x, y, w, h, *_ in rows:
                cv2.rectangle(
                    annotated, (round(x), round(y)), (round(x + w), round(y + h)), (255, 255, 0), 2
                )
                cv2.putText(
                    annotated,
                    str(int(identity)),
                    (round(x), max(15, round(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    1,
                )
            overview = cv2.resize(annotated, (1600, round(height * 1600 / width)))
            banner = np.full((32, 1600, 3), 22, np.uint8)
            cv2.putText(
                banner,
                f"Publisher GT alignment / {MATCH} f{frame} - NOT model output",
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (240, 240, 240),
                1,
            )
            overviews.append(np.vstack([banner, overview]))
            for identity in [1, 5, 9, 13, 17, 22]:
                x, y, w, h = rows[rows[:, 1] == identity][0, 2:6]
                crop = annotated[
                    max(0, int(y) - 8) : min(height, int(y + h) + 9),
                    max(0, int(x) - 8) : min(width, int(x + w) + 9),
                ]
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
                    f"f{frame} ID{identity}",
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
        if not cv2.imwrite(str(target / name), pixels):
            raise RuntimeError("Could not save alignment diagnostic")
    write_json(
        target / "manifest.json",
        {
            "match": MATCH,
            "split": "train",
            "video": str(video),
            "labels": str(labels),
            "video_sha256": sha256_file(video),
            "labels_sha256": sha256_file(labels),
            "width": width,
            "height": height,
            "fps": fps,
            "frames": count,
            **stats,
            "sample_frames": frames,
            "publisher_video_hash_verified": False,
            "canonical_label_git_blob_verified": True,
            "training_admitted": False,
            "alignment_image_sha256": {name: sha256_file(target / name) for name in images},
        },
    )
    print(json.dumps(stats), flush=True)


def approve():
    target = OUT / MATCH / "alignment"
    manifest = target / "manifest.json"
    record = json.loads(manifest.read_text())
    for kind in ["video", "labels"]:
        if sha256_file(Path(record[kind])) != record[kind + "_sha256"]:
            raise ValueError("Source changed since sampled visual check")
    for name, checksum in record["alignment_image_sha256"].items():
        if sha256_file(target / name) != checksum:
            raise ValueError("Preview changed")
    write_json(
        target / "visual-review.json",
        {
            "reviewer": "assistant visual spot-check",
            "reviewed_at": datetime.now(UTC).isoformat(),
            "status": "sampled_alignment_accepted",
            "source_manifest_sha256": sha256_file(manifest),
            "limits": "Three source frames and 18 native player crops, not exhaustive annotation verification. "
            "No user approval claimed; existing reviewed ball labels and splits unchanged.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "align", "approve"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "approve":
        approve()
    else:
        {"acquire": acquire, "align": align}[stage](plan())
