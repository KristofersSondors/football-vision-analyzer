"""Native-pixel diagnostic crops of known-player observations lost by field/NMS gates.

Ground truth is used only for this diagnostic, never as tracker input or new training data.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
from benchmark_player_motion_candidates import BASE, ROOT, SOURCES, VIDEO, load_batches
from scipy.optimize import linear_sum_assignment

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import box_iou_matrix


def matches(truth, rows):
    boxes = [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows]
    iou = box_iou_matrix(np.asarray([t[1] for t in truth]), np.asarray(boxes))
    a, b = linear_sum_assignment(iou, maximize=True)
    return {int(i): int(j) for i, j in zip(a, b, strict=True) if iou[i, j] >= 0.5}


def main():
    out = BASE / "field-overlap-audit-v1"
    out.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    gt = np.loadtxt(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=",")
    batches = load_batches(SOURCES["exposed-5750"][0])
    cases, seen = [], set()
    for f, raw in sorted(batches.items()):
        if f % 10:
            continue
        truth = [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        accepted, _ = gate.partition(raw)
        kept = class_aware_nms(accepted, iou_threshold=0.4)
        before, field, final = matches(truth, raw), matches(truth, accepted), matches(truth, kept)
        for index, source in before.items():
            if index in final:
                continue
            stage = "FIELD" if index not in field else "NMS"
            identity, box = truth[index]
            if (stage, identity) in seen or sum(c["stage"] == stage for c in cases) >= 8:
                continue
            seen.add((stage, identity))
            cases.append(
                {
                    "frame": f,
                    "gt_id": identity,
                    "gt_box": box,
                    "stage": stage,
                    "source": raw[source].to_dict(),
                }
            )
    cap = cv2.VideoCapture(str(VIDEO))
    tiles = []
    polygon = np.asarray(
        [[x * 3840, y * 1906] for x, y in config.field_filter.normalized_polygon], np.int32
    )
    try:
        for i, case in enumerate(cases):
            f = case["frame"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, image = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f + 1:
                raise ValueError("Failed to decode diagnostic source frame")
            cv2.polylines(image, [polygon], True, (255, 255, 255), 2)
            x1, y1, x2, y2 = case["gt_box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            left = int(np.clip(cx - 220, 0, 3840 - 440))
            top = int(np.clip(cy - 120, 0, 1906 - 240))
            cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (255, 255, 0), 2)
            b = case["source"]["bbox"]
            cv2.rectangle(
                image,
                (round(b["x1"]), round(b["y1"])),
                (round(b["x2"]), round(b["y2"])),
                (0, 100, 255),
                1,
            )
            crop = image[top : top + 240, left : left + 440]
            tile = np.full((292, 480, 3), 22, np.uint8)
            tile[42:282, 20:460] = crop
            cv2.putText(
                tile,
                f"{case['stage']} f{f} / labelled player {case['gt_id']}",
                (12, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (230, 230, 230),
                1,
            )
            cv2.putText(
                tile,
                "cyan=GT orange=raw white=manual pitch boundary",
                (12, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (180, 180, 180),
                1,
            )
            cv2.imwrite(str(out / f"case-{i:02d}.jpg"), tile)
            tiles.append(tile)
    finally:
        cap.release()
    if not tiles:
        raise ValueError("No diagnostic losses found")
    columns = 4
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 22))
    sheet = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])
    cv2.imwrite(str(out / "contact-sheet.jpg"), sheet)
    (out / "cases.json").write_text(
        json.dumps(
            {
                "purpose": "diagnostic only, not training admission or official evaluation",
                "limits": "GT player identity does not imply currently inside pitch; inspect white boundary",
                "cases": cases,
            },
            indent=2,
        )
    )
    print(json.dumps({"cases": len(cases), "contact_sheet": str(out / "contact-sheet.jpg")}))


if __name__ == "__main__":
    main()
