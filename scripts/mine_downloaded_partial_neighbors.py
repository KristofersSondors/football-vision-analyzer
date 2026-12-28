"""New video frames near admitted training contacts; proposals, never truth.

Uses only training-match anchors. Different native frames are correlated views
of known contact events, not newly independent match moments. No validation or
locked-test pixels, no existing review files or immutable datasets are modified.
"""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/football-ball-balanced-100-full-v1/train/_annotations.coco.json"
OUT = ROOT / "outputs/discovery/downloaded-partial-contacts-20261027-v1"
SOURCES = {
    "c93ce8318ce9c12d59595f06ccadce8f321210dc56beb8c4cb4888b16f16f273": {
        "name": "france", "path": Path("data/local/tactical-match.mp4"), "quota": 24},
    "a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44": {
        "name": "night", "path": ROOT / "data/external/soccertrack-v2/117092-mot/117092.mp4", "quota": 10},
    "df9b2575159b520065df979cbe4e6c4d90985083f48733e29218ee8b513e281b": {
        "name": "amateur", "path": ROOT / "data/samples/amateur-game-38m39s-60s.mp4", "quota": 6},
}
OFFSETS_SECONDS = (-.30, -.15, -.05, .05, .15, .30)


def plan():
    coco = json.loads(BASE.read_text())
    boxes = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    occupied, candidates = defaultdict(set), defaultdict(list)
    for im in coco["images"]:
        source = next(s for s in coco["info"]["source_batches"] if im["file_name"].startswith(s["output_prefix"] + "-"))
        digest = source["source_sha256"]
        if digest not in SOURCES:
            continue
        # Derived clips without a verified frame-number transform are not used.
        frame = im.get("source_frame_index")
        if frame is None:
            continue
        occupied[digest].add(frame)
        if im.get("ball_visibility") != "visible_partial" or im["id"] not in boxes or im.get("ball_context") == "player_hands":
            continue
        x, y, w, h = boxes[im["id"]]
        crop = im.get("source_crop_xywh")
        if crop:
            x, y = x + crop[0], y + crop[1]
        candidates[digest].append({"anchor_image_id": im["id"], "anchor_frame": frame,
            "anchor_time": im["source_timestamp_seconds"], "box": [x, y, w, h],
            "context": im.get("ball_context", "unknown"), "match": source["source_match_id"],
            "source_sha256": digest})
    selected = []
    for digest, spec in SOURCES.items():
        ordered = sorted(candidates[digest], key=lambda a: (a["context"] not in {"keeper_hands", "body_overlap", "feet_contact"}, a["anchor_time"]))
        chosen = []
        for anchor in ordered:
            if all(abs(anchor["anchor_time"] - old["anchor_time"]) >= 2 for old in chosen):
                chosen.append(anchor)
                if len(chosen) == spec["quota"]:
                    break
        selected += chosen
    return coco, occupied, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    _, occupied, anchors = plan()
    print("available selected events", dict(Counter(SOURCES[a["source_sha256"]]["name"] for a in anchors)), flush=True)
    print("anchor contexts", dict(Counter(a["context"] for a in anchors)), flush=True)
    if args.preflight:
        return
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "images").mkdir()
    (OUT / "visual").mkdir()
    torch.set_num_threads(4)
    registry_path = ROOT / "data/annotations/balanced-hard-100-approved-v1/full-training-splits.json"
    registry = json.loads(registry_path.read_text())
    heldout = json.dumps({name: registry["splits"][name] for name in ("valid", "test")})
    protected = {str(BASE): sha256_file(BASE), str(registry_path): sha256_file(registry_path)}
    for digest, source in SOURCES.items():
        assert digest not in heldout
        assert sha256_file(source["path"]) == digest
        protected[str(source["path"])] = digest
    config = load_config(ROOT / "configs/ball-partial-offline-research-v1.json")
    checkpoint = ROOT / config.corroborated_detail.partial_contact_witness_path
    assert sha256_file(checkpoint) == config.corroborated_detail.partial_contact_witness_sha256
    protected[str(checkpoint)] = sha256_file(checkpoint)
    _write_json_atomic(OUT / "frozen-plan.json", {"protected_inputs": protected, "anchors": anchors,
        "offset_seconds": list(OFFSETS_SECONDS), "training_admitted": False, "final_test_opened": False,
        "limits": "New native frames of known training events; correlated neighbors, not independent new moments. Model boxes and anchor labels are NOT truth for these new frames."})
    detector = RFDETRDetector(replace(config.ball_detector, checkpoint_path=str(checkpoint),
        inference_resolution=896, threshold=.10, class_thresholds={0: .10}, tiled_class_ids=[]))
    records = []
    for event, anchor in enumerate(anchors, 1):
        digest = anchor["source_sha256"]
        spec = SOURCES[digest]
        cap = cv2.VideoCapture(str(spec["path"]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        assert abs(anchor["anchor_frame"] / fps - anchor["anchor_time"]) < .03
        x, y, w, h = anchor["box"]
        cw, ch = min(640, width), min(640, height)
        left = max(0, min(width - cw, round(x + w / 2 - cw / 2)))
        top = max(0, min(height - ch, round(y + h / 2 - ch / 2)))
        panels = []
        for seconds in OFFSETS_SECONDS:
            index = anchor["anchor_frame"] + round(seconds * fps)
            if index < 0 or index in occupied[digest] or any(r["source_sha256"] == digest and r["frame_index"] == index for r in records):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            assert ok
            crop = frame[top:top + ch, left:left + cw]
            name = f"event-{event:03d}-f{index:07d}.png"
            image_path = OUT / "images" / name
            cv2.imwrite(str(image_path), crop)
            ds = class_aware_nms(detector.detect(crop, frame_index=index, timestamp_seconds=index / fps), iou_threshold=.3)
            ds = sorted(ds, key=lambda d: ((d.bbox.x1 + d.bbox.width / 2 - (x + w / 2 - left)) ** 2
                + (d.bbox.y1 + d.bbox.height / 2 - (y + h / 2 - top)) ** 2, -d.confidence))[:3]
            proposals = [{"number": n + 1, "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height],
                "score": d.confidence} for n, d in enumerate(ds)]
            row = {"id": len(records) + 1, "event_id": event, "source_name": spec["name"],
                "source_video": str(spec["path"]), "source_sha256": digest, "source_match_id": anchor["match"],
                "frame_index": index, "timestamp_seconds": index / fps, "offset_seconds": seconds,
                "anchor_frame": anchor["anchor_frame"], "anchor_image_id": anchor["anchor_image_id"],
                "anchor_context": anchor["context"], "crop_xywh": [left, top, cw, ch], "file_name": name,
                "image_sha256": sha256_file(image_path), "proposals": proposals, "training_admitted": False}
            records.append(row)
            panel = np.full((760, 320, 3), 20, np.uint8)
            shown = crop.copy()
            for p in proposals:
                bx, by, bw, bh = p["bbox"]
                cv2.rectangle(shown, (round(bx), round(by)), (round(bx + bw), round(by + bh)), (255, 0, 255), 1)
                cv2.putText(shown, str(p["number"]), (round(bx) - 5, round(by) - 5), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 1)
            panel[35:355] = cv2.resize(shown, (320, 320))
            cv2.putText(panel, f"ID{row['id']} {spec['name']} {seconds:+.2f}s", (5, 23), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
            for n, p in enumerate(proposals[:2]):
                bx, by, bw, bh = p["bbox"]
                sx = max(0, min(cw - 96, round(bx + bw / 2 - 48)))
                sy = max(0, min(ch - 96, round(by + bh / 2 - 48)))
                small = crop[sy:sy + 96, sx:sx + 96]
                panel[380 + n * 180:540 + n * 180, :160] = cv2.resize(small, (160, 160), interpolation=cv2.INTER_NEAREST)
                boxed = small.copy()
                cv2.rectangle(boxed, (round(bx - sx), round(by - sy)), (round(bx + bw - sx), round(by + bh - sy)), (255, 0, 255), 1)
                panel[380 + n * 180:540 + n * 180, 160:] = cv2.resize(boxed, (160, 160), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, f"p{p['number']} {p['score']:.2f}", (5, 372 + n * 180), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            panels.append(panel)
        cap.release()
        if panels:
            cv2.imwrite(str(OUT / "visual" / f"event-{event:03d}.png"), np.hstack(panels))
        _write_json_atomic(OUT / "discovery.json", {"records": records, "training_admitted": False,
            "source_counts": dict(Counter(r["source_name"] for r in records)), "events_completed": event})
        print("event", event, "of", len(anchors), "frames", len(records), flush=True)
    assert all(sha256_file(Path(p)) == d for p, d in protected.items())


if __name__ == "__main__":
    main()
