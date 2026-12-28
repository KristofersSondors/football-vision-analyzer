"""Before/after actual output overlays, without truth boxes or image enhancement."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import validate_partial_contact_runtime as audit

from football_vision.training.dashboard import read_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/partial-offline-video-20261026-v1"


def balls(path):
    result = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["label"] == "ball" and row.get("track_id") is not None:
            result[row["frame_index"]].append(row)
    return result


def main():
    report = read_json(OUT / "report.json")
    after_job, before_job = Path(report["candidate_job"]), Path(report["source_job"])
    before, after = balls(before_job / "detections.jsonl"), balls(after_job / "detections.jsonl")
    source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    cap = cv2.VideoCapture(str(source))
    panels = []
    for index in (230, 231):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Comparison source missing")
        for name, rows in (("Before: forward tracking", before[index]), ("After: offline confirmation", after[index])):
            rendered = frame.copy()
            for row in rows:
                box = row["bbox"]
                cv2.rectangle(rendered, (round(box["x1"]), round(box["y1"])),
                              (round(box["x2"]), round(box["y2"])), (255, 0, 255), 2)
            patch = rendered[580:900, 800:1120]
            panel = np.full((690, 640, 3), 20, np.uint8)
            panel[50:690] = cv2.resize(patch, (640, 640), interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel, f"{name} | frame {index}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
            panels.append(panel)
    cap.release()
    cv2.imwrite(str(OUT / "before-after.png"), np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:]))))
    audit.OUT = OUT
    additions = []
    for index, rows in ((230, after[230]), (231, before[231])):
        for row in rows:
            b = row["bbox"]
            additions.append({"image_id": index, "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
    audit.audit_images(source, additions)


if __name__ == "__main__":
    main()
