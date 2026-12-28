"""Create deterministic close-up evidence; never auto-approve external labels."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/external-ball-closeups-20260912"


def main():
    data = json.loads(
        (ROOT / "data/external/staged-football-ball-detection-v1/annotations.coco.json").read_text()
    )
    images = {i["id"]: i for i in data["images"]}
    groups = defaultdict(list)
    for a in data["annotations"]:
        groups[images[a["image_id"]]["source_video_group"]].append(a)
    OUT.mkdir(parents=True, exist_ok=True)
    samples, panels, overview = [], [], []
    for group, annotations in sorted(groups.items()):
        ordered = sorted(annotations, key=lambda a: (a["area"], a["id"]))
        for rank, index in [
            ("smallest", 0),
            ("median", len(ordered) // 2),
            ("largest", len(ordered) - 1),
        ]:
            a = ordered[index]
            item = images[a["image_id"]]
            frame = cv2.imread(str(ROOT / item["file_name"]))
            if frame is None:
                raise ValueError(item["file_name"])
            x, y, w, h = a["bbox"]
            cx, cy = x + w / 2, y + h / 2
            radius = max(48, int(max(w, h) * 3))
            x0, y0 = max(0, int(cx - radius)), max(0, int(cy - radius))
            x1, y1 = min(frame.shape[1], int(cx + radius)), min(frame.shape[0], int(cy + radius))
            crop = frame[y0:y1, x0:x1].copy()
            annotated = crop.copy()
            cv2.rectangle(
                annotated,
                (round(x - x0), round(y - y0)),
                (round(x + w - x0), round(y + h - y0)),
                (255, 0, 255),
                1,
            )
            panel = np.zeros((290, 640, 3), np.uint8)
            for offset, im in [(0, crop), (320, annotated)]:
                resized = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST)
                panel[34:290, offset : offset + 256] = resized
            cv2.putText(
                panel,
                f"{group} {rank} image={item['id']} box={w:.1f}x{h:.1f}px",
                (5, 20),
                0,
                0.48,
                (255, 255, 255),
                1,
            )
            panels.append(panel)
            samples.append(
                {
                    "image_id": item["id"],
                    "annotation_id": a["id"],
                    "group": group,
                    "rank": rank,
                    "bbox": a["bbox"],
                    "source": item["file_name"],
                }
            )
            if rank == "median":
                whole = cv2.resize(frame, (640, 360))
                cv2.putText(whole, group, (10, 25), 0, 0.7, (255, 0, 255), 2)
                overview.append(whole)
    for name, tiles, per_page in [("closeups", panels, 6), ("groups", overview, 4)]:
        for start in range(0, len(tiles), per_page):
            chunk = tiles[start : start + per_page]
            chunk += [np.zeros_like(tiles[0]) for _ in range(per_page - len(chunk))]
            sheet = np.vstack([np.hstack(chunk[i : i + 2]) for i in range(0, per_page, 2)])
            cv2.imwrite(str(OUT / f"{name}-{start // per_page + 1}.jpg"), sheet)
    report = {
        "images": len(images),
        "annotations": len(data["annotations"]),
        "groups": len(groups),
        "sampled": len(samples),
        "selection": "smallest, median and largest area per video group",
        "boxes_under_4px_short_side": sum(min(a["bbox"][2:]) < 4 for a in data["annotations"]),
        "boxes_under_8px_short_side": sum(min(a["bbox"][2:]) < 8 for a in data["annotations"]),
        "training_admitted": False,
        "samples": samples,
    }
    (OUT / "inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}))


if __name__ == "__main__":
    main()
