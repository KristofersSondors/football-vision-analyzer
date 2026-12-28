"""Native adjacent-frame evidence for manual ball identity review, not labels."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "outputs/discovery/soccertrack-118575-pitch-30-v1"
OUT = ROOT / "outputs/discovery/soccertrack-118575-temporal-30-v1"


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    cases = json.loads((DISC / "discovery.json").read_text())["cases"]
    evidence = []
    for case in cases:
        if not case["proposals"]:
            continue
        cap = cv2.VideoCapture(case["source_video"])
        x, y, w, h = case["proposals"][0]["bbox"]
        panels = []
        paths = []
        for offset in (-10, -5, 0, 5, 10):
            frame_index = case["frame_index"] + offset
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {case['id']}/{frame_index}")
            left = max(0, min(frame.shape[1] - 384, round(x + w / 2 - 192)))
            top = max(0, min(frame.shape[0] - 384, round(y + h / 2 - 192)))
            patch = frame[top:top + 384, left:left + 384].copy()
            filename = f"case-{case['id']:03d}-frame-{frame_index:06d}.png"
            cv2.imwrite(str(OUT / filename), patch)
            row = np.full((594, 384, 3), 22, np.uint8)
            row[26:410] = patch
            cv2.putText(row, f"id{case['id']} half{case['half']} frame{frame_index}",
                        (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (255,255,255), 1)
            # Original candidate center is held fixed so motion/identity can be
            # checked without pretending neighboring frames share a label.
            small = frame[round(y+h/2)-48:round(y+h/2)+48,
                          round(x+w/2)-48:round(x+w/2)+48]
            row[414:594, 102:282] = cv2.resize(small, (180,180), interpolation=cv2.INTER_NEAREST)
            panels.append(row)
            paths.append({"frame_index": frame_index, "crop_xywh": [left,top,384,384], "file": filename})
        cap.release()
        cv2.imwrite(str(OUT / f"temporal-{case['id']:03d}.png"), np.hstack(panels))
        evidence.append({"case_id":case["id"], "frames":paths, "training_admitted":False})
        print(f"Adjacent evidence {case['id']}", flush=True)
    (OUT / "evidence.json").write_text(json.dumps({"cases":evidence,"labels":False},indent=2))


if __name__ == "__main__":
    main()
