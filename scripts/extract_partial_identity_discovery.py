"""Generate native pixels and magnifiers for manual keeper-ball inspection."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/identity-partial-discovery-v1"


def main():
    source = ROOT / "data/samples/amateur-game-38m39s-60s.mp4"
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    records = []
    for index in range(20):
        frame_index = round((47.9 + .1 * index) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, pixels = cap.read()
        if not ok:
            raise ValueError("Failed to decode candidate")
        name = f"amateur-{index:02d}-f{frame_index}.png"
        cv2.imwrite(str(OUT / name), pixels)
        records.append({"index": index, "frame_index": frame_index,
                        "timestamp_seconds": frame_index / fps, "file_name": name,
                        "width": pixels.shape[1], "height": pixels.shape[0]})
    cap.release()
    (OUT / "amateur-candidates.json").write_text(json.dumps({"fps": fps, "source": str(source), "frames": records}, indent=2))
    for start in range(0, 20, 10):
        sheet = np.zeros((5 * 260, 2 * 600, 3), dtype=np.uint8)
        for j, record in enumerate(records[start:start + 10]):
            px = cv2.imread(str(OUT / record["file_name"]))
            # Inspect a wide keeper region, no detector boxes or interpolated labels.
            crop = px[380:640, 700:1300]
            tile = cv2.resize(crop, (600, 230))
            y, x = (j // 2) * 260, (j % 2) * 600
            sheet[y:y + 230, x:x + 600] = tile
            cv2.putText(sheet, f"ID {record['index']} t={record['timestamp_seconds']:.3f}",
                        (x + 5, y + 253), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.imwrite(str(OUT / f"keeper-{start:02d}.jpg"), sheet)


if __name__ == "__main__":
    main()
