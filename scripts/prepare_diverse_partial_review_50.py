"""Stage 50 spaced, training-only partial-ball drafts for visual review.

Each target is a new adjacent video frame near a previously reviewed partial-ball
anchor. A template match suggests a box; neither that box nor its visibility is
ground truth until individually corrected/accepted in the review desk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/annotations/diverse-partial-review-50-20260929-v2"
AUDIT = ROOT / "outputs/diverse-partial-review-50-20260929-v2"
REGISTRY = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
PREVIOUS_AMATEUR = ROOT / "outputs/partial-ball-review-100-20260929-v2/manifest.json"
VISUALLY_REJECTED_ANCHORS = {
    "amateur": {77802, 79363, 109730, 138898},  # post, background, or unrelated pixels
    "france": {160248},  # box is on the player, not visually confirmed ball pixels
    "soccertrack": set(),
}
SOURCES = {
    "amateur": {
        "video": Path("data/local/amateur-game.mp4"),
        "sha256": "ad505e8e541370b5b8105dcc67c6d66cca1b38677cef11e8601eb2b811ec5ae3",
        "match": "afa-olaine-v-fs-metta", "count": 35, "spacing_seconds": 20,
        "batches": [ROOT / f"data/annotations/review-1000-20260928/amateur-{n:02d}-visual-v2"
                    for n in range(1, 5)],
    },
    "france": {
        "video": Path("data/local/tactical-match.mp4"),
        "sha256": "c93ce8318ce9c12d59595f06ccadce8f321210dc56beb8c4cb4888b16f16f273",
        "match": "france-v-united-states-2019-wwc", "count": 12, "spacing_seconds": 5,
        "batches": [ROOT / "data/annotations/ball-v3-train-france-usa",
                    ROOT / "data/annotations/ball-assistant-france-100-v1",
                    ROOT / "data/annotations/ball-fresh-france-100-v1"],
    },
    "soccertrack": {
        "video": ROOT / "data/external/soccertrack-v2/117092-mot/117092.mp4",
        "sha256": "a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44",
        "match": "soccertrack-v2-117092", "count": 3, "spacing_seconds": 10,
        "batches": [ROOT / "data/annotations/ball-fresh-soccertrack-100-manual-v2",
                    ROOT / "data/annotations/ball-night-contact-16-v1",
                    ROOT / "data/annotations/soccertrack-ball-boot-assisted-v1"],
    },
}


def _incumbent_frames(registry: dict, source_sha: str) -> set[int]:
    used = set()
    for batch in registry["splits"]["train"]["batches"]:
        if source_sha not in {batch.get("source_sha256"), batch.get("parent_source_sha256")}:
            continue
        path = ROOT / batch["batch_dir"] / "annotations.reviewed.coco.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for image in data["images"]:
            frame = image.get("parent_source_frame_index", image.get("source_frame_index"))
            if frame is not None:
                used.add(int(frame))
    return used


def _anchors(source: dict) -> list[dict]:
    candidates = []
    for batch in source["batches"]:
        data = json.loads((batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
        if source["sha256"] not in {data["info"].get("source_sha256"),
                                    data["info"].get("parent_source_sha256")}:
            raise ValueError(f"Wrong parent video for {batch}")
        boxes = {int(item["image_id"]): item["bbox"] for item in data["annotations"]}
        for image in data["images"]:
            if image.get("ball_visibility") != "visible_partial":
                continue
            image_id = int(image["id"])
            if image_id not in boxes:
                raise ValueError(f"Visible anchor lacks ball box: {batch} {image_id}")
            candidates.append({"batch": batch, "image": image, "box": boxes[image_id],
                               "time": float(image["source_timestamp_seconds"]),
                               "frame": int(image.get("parent_source_frame_index",
                                                      image["source_frame_index"]))})
    return sorted(candidates, key=lambda row: row["time"])


def _match(anchor, next_frame, box) -> tuple[list[float], float]:
    x, y, w, h = map(float, box)
    ix, iy, iw, ih = round(x), round(y), max(5, round(w)), max(5, round(h))
    pad = max(4, round(min(iw, ih) * .3))
    x0, y0 = max(0, ix-pad), max(0, iy-pad)
    x1, y1 = min(anchor.shape[1], ix+iw+pad), min(anchor.shape[0], iy+ih+pad)
    template = cv2.cvtColor(anchor[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    radius = max(35, 3*max(iw, ih))
    sx0, sy0 = max(0, x0-radius), max(0, y0-radius)
    sx1, sy1 = min(next_frame.shape[1], x1+radius), min(next_frame.shape[0], y1+radius)
    search = cv2.cvtColor(next_frame[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
    _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
    dx, dy = sx0+point[0]-x0, sy0+point[1]-y0
    return [round(x+dx, 1), round(y+dy, 1), round(w, 1), round(h, 1)], float(score)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Check source-moment availability without writing")
    args = parser.parse_args()
    if args.preflight:
        registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        for name, source in SOURCES.items():
            occupied = _incumbent_frames(registry, source["sha256"])
            previous_amateur = [int(row["source_frame_index"]) for row in
                                json.loads(PREVIOUS_AMATEUR.read_text(encoding="utf-8"))]
            chosen = []
            for anchor in _anchors(source):
                if anchor["frame"] + 1 in occupied:
                    continue
                if anchor["frame"] in VISUALLY_REJECTED_ANCHORS[name]:
                    continue
                if name == "amateur" and any(abs(anchor["frame"]-old) <= 5
                                             for old in previous_amateur):
                    continue
                if all(abs(anchor["time"]-old) >= source["spacing_seconds"] for old in chosen):
                    chosen.append(anchor["time"])
            print(f"{name}: {len(chosen)} potential spaced moments; need {source['count']}")
        return
    if DEST.exists() or AUDIT.exists():
        raise FileExistsError("Refusing to overwrite review data")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    previous_amateur = [int(row["source_frame_index"]) for row in
                        json.loads(PREVIOUS_AMATEUR.read_text(encoding="utf-8"))]
    held_out = json.dumps({name: registry["splits"][name] for name in ("valid", "test")})
    (DEST / "images").mkdir(parents=True)
    AUDIT.mkdir(parents=True)
    images, drafts, manifest = [], {}, []
    for name, source in SOURCES.items():
        video = source["video"]
        if not video.is_file() or sha256_file(video) != source["sha256"]:
            raise ValueError(f"Video missing or changed: {video}")
        if source["sha256"] in held_out:
            raise ValueError(f"Held-out source cannot enter training review: {name}")
        if not any(source["sha256"] in {row.get("source_sha256"), row.get("parent_source_sha256")}
                   for row in registry["splits"]["train"]["batches"]):
            raise ValueError(f"Source not assigned to train: {name}")
        occupied = _incumbent_frames(registry, source["sha256"])
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"Cannot decode {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        selected_times = []
        selected = 0
        for anchor in _anchors(source):
            if selected >= source["count"]:
                break
            target_frame = anchor["frame"] + 1
            if anchor["frame"] in VISUALLY_REJECTED_ANCHORS[name]:
                continue
            if name == "amateur" and any(abs(anchor["frame"]-old) <= 5
                                         for old in previous_amateur):
                continue
            if target_frame in occupied or any(abs(anchor["time"]-t) < source["spacing_seconds"]
                                               for t in selected_times):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            okay, frame = cap.read()
            if not okay:
                continue
            reference = cv2.imread(str(anchor["batch"] / "images" / anchor["image"]["file_name"]))
            if reference is None or reference.shape[:2] != frame.shape[:2]:
                continue
            box, score = _match(reference, frame, anchor["box"])
            if score < 0.55:
                continue
            image_id = len(images) + 1
            file_name = f"{name}-f{target_frame}.jpg"
            if not cv2.imwrite(str(DEST / "images" / file_name), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"Cannot write {file_name}")
            images.append({"id": image_id, "file_name": file_name,
                           "width": frame.shape[1], "height": frame.shape[0],
                           "ball_visibility": "unreviewed", "source_frame_index": target_frame,
                           "source_timestamp_seconds": target_frame/fps,
                           "parent_source_frame_index": target_frame,
                           "parent_source_timestamp_seconds": target_frame/fps,
                           "source_video": str(video), "source_sha256": source["sha256"],
                           "parent_source_video": str(video),
                           "parent_source_sha256": source["sha256"],
                           "source_match_id": source["match"], "intended_split": "train"})
            drafts[str(image_id)] = {
                "visibility": "visible_partial", "bbox": box, "source_annotation_id": None,
                "reason": "Unverified ball proposal in a new neighboring frame. Check exact ball pixels, visibility, and spare-ball identity before saving. Never train directly from this draft."}
            manifest.append({"image_id": image_id, "source": name, "source_frame_index": target_frame,
                             "anchor_frame_index": anchor["frame"], "anchor_batch": str(anchor["batch"].relative_to(ROOT)),
                             "anchor_image_id": anchor["image"]["id"],
                             "template_score": round(score, 4), "distinct_moment": True,
                             "draft_not_ground_truth": True})
            selected_times.append(anchor["time"])
            selected += 1
        cap.release()
        if selected != source["count"]:
            raise ValueError(f"Only {selected}/{source['count']} {name} candidates qualified; incomplete batch is not reviewable")
        print(f"{name}: {selected} spaced moments", flush=True)
    base = DEST / "annotations.coco.json"
    _write_json_atomic(base, {
        "info": {"annotation_task": "ball", "annotation_status": "unreviewed",
                 "description": "50 spaced-moment partial-ball proposals from three training-only matches",
                 "source_layout": "per_image", "intended_split": "train",
                 "training_admitted": False,
                 "limitations": "Template-matched neighboring frames; boxes and visibility are provisional until individual visual review."},
        "images": images, "annotations": [], "categories": [{"id": 1, "name": "ball"}],
        "licenses": []})
    _write_json_atomic(DEST / "review-drafts.json", {
        "schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(base),
        "author": "assistant_temporal_proposals", "human_approved": False,
        "method": "One new frame near reviewed partial-ball anchors, spaced across distinct moments in three training matches; local template matching is only a suggestion.",
        "drafts": drafts})
    _write_json_atomic(AUDIT / "manifest.json", manifest)
    progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
    if progress["total"] != 50 or progress["reviewed"] != 0:
        raise AssertionError(progress)
    print(json.dumps({"review": str(DEST), "progress": progress}))


if __name__ == "__main__":
    main()
