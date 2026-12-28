"""Train-source-only discovery from restored originals; model proposals are not labels."""

import argparse
import bisect
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/discovery/restored-full-games-20261027-v1"
VIDEO_DIR = Path("data/local Items/Files/Videos")
SOURCES = {
    "mettarfs": {"sha256": "f95b6c332ccb5c88f29cc437f700517cf82afecc25c922c0d5d40c30a6adfe2a",
                 "match": "mettarfs-user-video-20261001"},
    "amateur-game": {"sha256": "ad505e8e541370b5b8105dcc67c6d66cca1b38677cef11e8601eb2b811ec5ae3",
                     "match": "afa-olaine-v-fs-metta"},
}
CHECKPOINT = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1/final-epoch-2.pth"
CHECKPOINT_SHA = "d4461233b2675a8bbcaad48a7d1fbe2880dcb25ff8bc30e2745fece4d58ca02e"
REGISTRY = ROOT / "data/annotations/downloaded-contact-checked-69-20261027-v1/training-splits.json"


def separated_frames(count, fps, occupied, *, quota=96, margin_seconds=8):
    """Deterministic broad sampling, far from known native-frame labels."""
    occupied = sorted(set(occupied))
    margin = round(margin_seconds * fps)
    chosen = []
    candidates = np.linspace(round(90 * fps), count - round(90 * fps), quota * 5,
                             dtype=np.int64)
    for desired in np.linspace(round(90 * fps), count - round(90 * fps), quota):
        for frame in sorted(candidates, key=lambda f: abs(f - desired)):
            frame = int(frame)
            i = bisect.bisect_left(occupied, frame)
            near = occupied[max(0, i - 1):i + 1]
            if any(abs(frame - known) <= margin for known in near):
                continue
            if any(abs(frame - old) < 20 * fps for old in chosen):
                continue
            chosen.append(frame)
            break
    return sorted(set(chosen))


def known_native_frames():
    occupied = {s["sha256"]: set() for s in SOURCES.values()}
    paths = sorted((ROOT / "data/annotations").rglob("annotations*.coco.json"))
    considered = []
    for path in paths:
        # Original-source coordinates only. Clip-parent frame metadata with an
        # unverified transform must not masquerade as full-video coordinates.
        data = read_json(path)
        info = data.get("info", {})
        relevant = False
        for im in data.get("images", []):
            digest = im.get("source_sha256", info.get("source_sha256"))
            if digest in occupied and im.get("source_frame_index") is not None:
                occupied[digest].add(int(im["source_frame_index"]))
                relevant = True
        if relevant:
            considered.append({"path": str(path), "sha256": sha256_file(path)})
    return occupied, considered


def save_pages(records, directory):
    directory.mkdir(exist_ok=True)
    tiles = []
    for row in records:
        pixels = cv2.imread(str(OUT / "frames" / row["file_name"]))
        height, width = pixels.shape[:2]
        tile = np.full((770, 480, 3), 18, np.uint8)
        cv2.putText(tile, f"ID{row['id']} {row['source_name']} {row['timestamp_seconds']:.2f}s",
                    (5, 22), 0, .53, (255, 255, 255), 1)
        shown = cv2.resize(pixels, (480, 270))
        for p in row["proposals"]:
            x, y, w, h = p["bbox"]
            cv2.rectangle(shown, (round(x * 480 / width), round(y * 270 / height)),
                          (round((x + w) * 480 / width), round((y + h) * 270 / height)),
                          (255, 0, 255), 1)
        tile[32:302] = shown
        for j, p in enumerate(row["proposals"][:2]):
            x, y, w, h = p["bbox"]
            side = 112
            left = max(0, min(width - side, round(x + w / 2 - side / 2)))
            top = max(0, min(height - side, round(y + h / 2 - side / 2)))
            crop = pixels[top:top + side, left:left + side].copy()
            boxed = crop.copy()
            cv2.rectangle(boxed, (round(x - left), round(y - top)),
                          (round(x + w - left), round(y + h - top)), (255, 0, 255), 1)
            yy = 332 + j * 216
            cv2.putText(tile, f"P{p['number']} {p['score']:.2f} clean | proposed box", (5, yy - 7),
                        0, .48, (255, 255, 255), 1)
            tile[yy:yy + 200, 20:220] = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_NEAREST)
            tile[yy:yy + 200, 260:460] = cv2.resize(boxed, (200, 200), interpolation=cv2.INTER_NEAREST)
        tiles.append(tile)
    for start in range(0, len(tiles), 4):
        group = tiles[start:start + 4]
        group += [np.zeros_like(tiles[0])] * (4 - len(group))
        cv2.imwrite(str(directory / f"page-{start // 4 + 1:03d}.jpg"),
                    np.vstack([np.hstack(group[:2]), np.hstack(group[2:])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota", type=int, default=96)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.quota <= 200:
        raise ValueError("Bound discovery to1..200 frames per game")
    registry = read_json(REGISTRY)
    heldout = str({s: registry["splits"][s] for s in ("valid", "test")})
    occupied, label_sources = known_native_frames()
    protected = {str(REGISTRY): sha256_file(REGISTRY), str(CHECKPOINT): CHECKPOINT_SHA}
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("Changed discovery checkpoint")
    plan = []
    for name, source in SOURCES.items():
        path = VIDEO_DIR / f"{name}.mp4"
        digest = sha256_file(path)
        if digest != source["sha256"] or digest in heldout or source["match"] in heldout:
            raise ValueError("Wrong source or held-out match")
        cap = cv2.VideoCapture(str(path))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count <= 180 * fps:
            raise ValueError("Source does not decode or is too short")
        frames = separated_frames(count, fps, occupied[digest], quota=args.quota)
        plan.append({"name": name, "path": str(path), "sha256": digest, "match": source["match"],
                     "fps": fps, "frame_count": count, "frames": frames,
                     "excluded_known_native_frames": len(occupied[digest])})
        protected[str(path)] = digest
        cap.release()
    print([{k: row[k] for k in ("name", "fps", "frame_count", "excluded_known_native_frames")}
           | {"new_moments": len(row["frames"])} for row in plan], flush=True)
    if args.preflight:
        return
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "frames").mkdir()
    _write_json_atomic(OUT / "frozen-plan.json", {"sources": plan, "protected_inputs": protected,
        "existing_native_label_sources": label_sources, "training_admitted": False,
        "heldout_opened": False, "minimum_seconds_from_known_frames": 8,
        "limits": "Broad training-game discovery, not a new-match test. Missing proposals stay unknown. Amateur clip-to-original offset has not been established, so separation is guaranteed only against correctly indexed full-original labels."})
    torch.set_num_threads(4)
    config = load_config(ROOT / "configs/ball-partial-offline-research-v1.json").ball_detector
    detector = RFDETRDetector(replace(config, checkpoint_path=str(CHECKPOINT),
        inference_resolution=896, threshold=.18, class_thresholds={0: .18},
        tiled_class_ids=[0], tile_rows=2, tile_columns=2, tile_overlap_ratio=.15))
    records = []
    for source in plan:
        cap = cv2.VideoCapture(source["path"])
        for frame_index in source["frames"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, pixels = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {source['name']}:{frame_index}")
            ds = class_aware_nms(detector.detect(pixels, frame_index=frame_index,
                                timestamp_seconds=frame_index / source["fps"]), iou_threshold=.3)
            ds = sorted(ds, key=lambda d: -d.confidence)[:2]
            filename = f"{source['name']}-f{frame_index:08d}.jpg"
            if not cv2.imwrite(str(OUT / "frames" / filename), pixels,
                               [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise RuntimeError("Cannot save frame")
            records.append({"id": len(records) + 1, "source_name": source["name"],
                "source_video": source["path"], "source_sha256": source["sha256"],
                "source_match_id": source["match"], "fps": source["fps"],
                "frame_index": frame_index, "timestamp_seconds": frame_index / source["fps"],
                "width": pixels.shape[1], "height": pixels.shape[0], "file_name": filename,
                "proposals": [{"number": i + 1, "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height],
                               "score": d.confidence} for i, d in enumerate(ds)],
                "training_admitted": False})
            _write_json_atomic(OUT / "discovery.json", {"records": records,
                "source_counts": dict(Counter(r["source_name"] for r in records)),
                "training_admitted": False, "status": "running"})
            if len(records) % 4 == 0:
                save_pages(records[-4:], OUT / "latest")
                print("discovery", len(records), "of", sum(len(s["frames"]) for s in plan), flush=True)
        cap.release()
    save_pages(records, OUT / "visual")
    _write_json_atomic(OUT / "discovery.json", {"records": records,
        "source_counts": dict(Counter(r["source_name"] for r in records)),
        "training_admitted": False, "status": "ready_for_visual_triage"})
    for path, digest in protected.items():
        if sha256_file(Path(path)) != digest:
            raise RuntimeError(f"Protected input changed: {path}")


if __name__ == "__main__":
    main()
