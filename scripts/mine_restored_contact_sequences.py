"""Inspect temporal neighborhoods of explicitly selected new discovery moments."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from discover_restored_full_games import CHECKPOINT, CHECKPOINT_SHA, ROOT
from discover_restored_full_games import OUT as DISCOVERY

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT / "outputs/discovery/restored-full-games-contact-sequences-20261027-v1"
OFFSETS = (-.3, -.15, -.05, 0, .05, .15, .3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices", required=True, type=Path)
    args = parser.parse_args()
    choices = read_json(args.choices)["choices"]
    if not 1 <= len(choices) <= 40 or len({c["discovery_id"] for c in choices}) != len(choices):
        raise ValueError("Choose1..40 distinct visually triaged moments")
    discovery = read_json(DISCOVERY / "discovery.json")
    rows = {row["id"]: row for row in discovery["records"]}
    plan = read_json(DISCOVERY / "frozen-plan.json")
    for path, digest in plan["protected_inputs"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("Discovery source changed")
    if sha256_file(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("Checkpoint changed")
    OUT.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "scenes", "visual"):
        (OUT / folder).mkdir()
    _write_json_atomic(OUT / "frozen-plan.json", {"choices": choices,
        "discovery_sha256": sha256_file(DISCOVERY / "discovery.json"),
        "choice_file_sha256": sha256_file(args.choices), "offset_seconds": list(OFFSETS),
        "training_admitted": False, "checkpoint_sha256": CHECKPOINT_SHA})
    from dataclasses import replace
    torch.set_num_threads(4)
    config = load_config(ROOT / "configs/ball-partial-offline-research-v1.json").ball_detector
    detector = RFDETRDetector(replace(config, checkpoint_path=str(CHECKPOINT),
        inference_resolution=896, threshold=.12, class_thresholds={0: .12}, tiled_class_ids=[]))
    records = []
    for event, choice in enumerate(choices, 1):
        anchor = rows[choice["discovery_id"]]
        proposal = next(p for p in anchor["proposals"] if p["number"] == choice["proposal"])
        x, y, w, h = proposal["bbox"]
        width, height = anchor["width"], anchor["height"]
        side = min(640, width, height)
        left = max(0, min(width - side, round(x + w / 2 - side / 2)))
        top = max(0, min(height - side, round(y + h / 2 - side / 2)))
        cap = cv2.VideoCapture(anchor["source_video"])
        panels = []
        for delta in OFFSETS:
            index = anchor["frame_index"] + round(delta * anchor["fps"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Cannot decode contact context")
            pixels = frame[top:top + side, left:left + side]
            ds = class_aware_nms(detector.detect(pixels, frame_index=index,
                                timestamp_seconds=index / anchor["fps"]), iou_threshold=.3)
            # Nearest proposal ranking is discovery only; it never establishes identity.
            ds = sorted(ds, key=lambda d: ((d.bbox.x1 + d.bbox.width / 2 - (x + w / 2 - left)) ** 2
                    + (d.bbox.y1 + d.bbox.height / 2 - (y + h / 2 - top)) ** 2, -d.confidence))[:2]
            name = f"event{event:03d}-{anchor['source_name']}-f{index:08d}.png"
            cv2.imwrite(str(OUT / "images" / name), pixels)
            scene = f"event{event:03d}-f{index:08d}.jpg"
            cv2.imwrite(str(OUT / "scenes" / scene), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            props = [{"number": j + 1, "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height],
                      "score": d.confidence} for j, d in enumerate(ds)]
            row = {"id": len(records) + 1, "event_id": event, "anchor_discovery_id": anchor["id"],
                "source_name": anchor["source_name"], "source_video": anchor["source_video"],
                "source_sha256": anchor["source_sha256"], "source_match_id": anchor["source_match_id"],
                "fps": anchor["fps"], "frame_index": index, "timestamp_seconds": index / anchor["fps"],
                "offset_seconds": delta, "file_name": name, "scene_file": scene,
                "crop_xywh": [left, top, side, side], "image_sha256": sha256_file(OUT / "images" / name),
                "proposals": props, "training_admitted": False}
            records.append(row)
            panel = np.full((1080, 384, 3), 20, np.uint8)
            cv2.putText(panel, f"ID{row['id']} event{event} {delta:+.2f}s", (4, 24),
                        0, .58, (255, 255, 255), 1)
            shown = cv2.resize(pixels, (384, 384))
            for p in props:
                bx, by, bw, bh = p["bbox"]
                cv2.rectangle(shown, (round(bx * 384 / side), round(by * 384 / side)),
                              (round((bx + bw) * 384 / side), round((by + bh) * 384 / side)),
                              (255, 0, 255), 1)
            panel[36:420] = shown
            for j, p in enumerate(props):
                bx, by, bw, bh = p["bbox"]
                sx = max(0, min(side - 96, round(bx + bw / 2 - 48)))
                sy = max(0, min(side - 96, round(by + bh / 2 - 48)))
                yy = 460 + 310 * j
                panel[yy:yy + 288, 48:336] = cv2.resize(pixels[sy:sy + 96, sx:sx + 96],
                    (288, 288), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, f"p{p['number']} {p['score']:.2f} native origin {sx},{sy}",
                            (5, yy - 10), 0, .48, (255, 255, 255), 1)
            panels.append(panel)
        cap.release()
        for start in (0, 4):
            group = panels[start:start + 4]
            cv2.imwrite(str(OUT / "visual" / f"event-{event:03d}-part{start // 4 + 1}.png"),
                        np.hstack(group))
        _write_json_atomic(OUT / "discovery.json", {"records": records,
            "training_admitted": False, "events_completed": event, "events_total": len(choices)})
        print("contact event", event, "of", len(choices), flush=True)


if __name__ == "__main__":
    main()
