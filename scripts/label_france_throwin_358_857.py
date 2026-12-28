"""Prepare explicit, unapproved per-frame ball labels for one inspected throw-in.

Every selected box comes from a detector proposal or local white-ball pixels
within manually inspected trajectory windows. Missing/ambiguous frames stay
undecided. This never writes to the live review or training batch.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/ball-france-2min-full-20260928-pending-v1"
OUTPUT = ROOT / "outputs/two-minute-france-20260928/assistant-throwin-358-857-unapproved.json"
START, END = 358, 857


def _bright_components(pixels, x0, y0, x1, y1):
    hsv = cv2.cvtColor(pixels[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (179, 95, 255))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    results = []
    for index in range(1, n):
        x, y, width, height, area = map(int, stats[index])
        if 5 <= area <= 65 and 2 <= width <= 13 and 2 <= height <= 12:
            results.append((x + x0, y + y0, width, height, area))
    return results


def _proposal_for_track(proposals, expected, region, minimum_score):
    x0, x1, y0, y1 = region
    candidates = []
    for proposal in proposals:
        x, y, width, height = map(float, proposal["bbox"])
        center = (x + width / 2, y + height / 2)
        if not (x0 <= center[0] <= x1 and y0 <= center[1] <= y1):
            continue
        if not (2 <= width <= 16 and 2 <= height <= 16):
            continue
        score = float(proposal.get("score", 0))
        if score < minimum_score:
            continue
        distance = ((center[0] - expected[0]) ** 2 + (center[1] - expected[1]) ** 2) ** 0.5
        candidates.append((distance - score * 4, distance, proposal))
    if not candidates:
        return None
    _, distance, proposal = min(candidates, key=lambda item: item[0])
    return proposal if distance <= 18 else None


def _draft(visibility, bbox, method, proposal_id=None):
    return {
        "visibility": visibility,
        "bbox": [round(float(v), 2) for v in bbox] if bbox is not None else None,
        "source_annotation_id": proposal_id,
        "method": method,
        "review_required": True,
        "human_approved": False,
    }


def main() -> None:
    data = json.loads((BATCH / "annotations.coco.json").read_text())
    images = {int(image["id"]): image for image in data["images"]}
    proposals = {}
    for item in data["annotations"]:
        proposals.setdefault(int(item["image_id"]), []).append(item)
    rows = {}
    for image_id in range(START, END + 1):
        image = images[image_id]
        row = {
            "image_id": image_id,
            "source_frame_index": image["source_frame_index"],
            "source_timestamp_seconds": image["source_timestamp_seconds"],
            "decision": None,
        }
        if 358 <= image_id <= 379:
            row["decision"] = _draft(
                "out_of_frame", None,
                "continuation of user-reviewed off-camera run; time-ordered sideline frames inspected",
            )
        elif 383 <= image_id <= 410:
            fraction = (image_id - 383) / (408 - 383)
            expected = (45.9 + fraction * 46.0, 318.8 + fraction * 29.4)
            candidate = _proposal_for_track(
                proposals.get(image_id, []), expected, (25, 125, 300, 370), .25
            )
            if candidate is not None:
                row["decision"] = _draft(
                    "visible_blurred", candidate["bbox"],
                    "moving sideline ball, detector box selected by checked temporal path",
                    int(candidate["id"]),
                )
        elif 470 <= image_id <= 555:
            pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
            expected_x = 122.5 + (image_id - 470) * .205
            components = _bright_components(pixels, 105, 299, 165, 321)
            candidates = [
                part for part in components
                if part[1] <= 314 and abs(part[0] + part[2] / 2 - expected_x) <= 10
            ]
            if candidates:
                x, y, width, height, _ = min(
                    candidates,
                    key=lambda part: abs(part[0] + part[2] / 2 - expected_x)
                    + .5 * abs(part[1] + part[3] / 2 - 311),
                )
                bbox = [max(0, x - 2), max(0, y - 2), width + 4, height + 4]
                row["decision"] = _draft(
                    "visible_clear", bbox,
                    "white ball pixels above thrower's hands in inspected fixed sideline crop",
                )
        elif 683 <= image_id <= 857:
            fraction = (image_id - 683) / (857 - 683)
            expected = (154 - fraction * 12, 315 + fraction * 7)
            candidate = _proposal_for_track(
                proposals.get(image_id, []), expected, (115, 175, 290, 345), .22
            )
            if candidate is not None:
                row["decision"] = _draft(
                    "visible_stationary", candidate["bbox"],
                    "ground ball selected from stable checked touchline trajectory",
                    int(candidate["id"]),
                )
        rows[str(image_id)] = row
    counts = {}
    for row in rows.values():
        key = row["decision"]["visibility"] if row["decision"] else "undecided"
        counts[key] = counts.get(key, 0) + 1
    result = {
        "status": "assistant_provisional_not_training",
        "source_batch": BATCH.relative_to(ROOT).as_posix(),
        "image_id_range_inclusive": [START, END],
        "all_frames_considered": True,
        "not_individually_human_verified": True,
        "counts": counts,
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
