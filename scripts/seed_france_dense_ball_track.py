"""Seed a *provisional* ball flight from visually checked temporal anchors.

Never calls a missing detection invisible or fabricates an interpolated box.
The selected detector boxes still require user approval before training.
"""

from __future__ import annotations

import argparse
import json
from math import hypot
from pathlib import Path

from football_vision.training.review import _write_json_atomic


# Centers are source-pixel ball locations checked against ordered frame strips.
# Offsets are relative to the passage's first source frame, not video time.
ANCHORS = [
    (0, 253.0, 384.5),
    (20, 275.0, 295.0),
    (40, 287.5, 229.0),
    (60, 294.5, 184.5),
    (80, 302.5, 164.5),
    (100, 310.5, 167.5),
    (120, 317.5, 178.0),
    (140, 326.0, 197.0),
    (160, 325.0, 227.5),
    (175, 308.5, 230.5),
    (190, 271.5, 205.5),
    (205, 230.5, 187.0),
    (215, 200.5, 179.0),
    (235, 140.0, 177.0),
    (253, 93.0, 193.0),
    (273, 49.0, 232.0),
]


def target_center(offset: int) -> tuple[float, float]:
    for (a_frame, a_x, a_y), (b_frame, b_x, b_y) in zip(ANCHORS, ANCHORS[1:]):
        if a_frame <= offset <= b_frame:
            fraction = (offset - a_frame) / (b_frame - a_frame)
            return a_x + fraction * (b_x - a_x), a_y + fraction * (b_y - a_y)
    raise ValueError(f"Frame {offset} is outside the seeded flight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for start in (0, 120, 240):
        rows.extend(
            json.loads((args.proposals / f"proposals-{start:05d}.json").read_text())["rows"]
        )
    if len(rows) < ANCHORS[-1][0] + 1:
        raise ValueError("The required proposal chunks are incomplete")
    selected = []
    for offset, row in enumerate(rows[: ANCHORS[-1][0] + 1]):
        expected_x, expected_y = target_center(offset)
        candidates = []
        for rank, proposal in enumerate(row["proposals"]):
            x, y, w, h = proposal["bbox"]
            distance = hypot(x + w / 2 - expected_x, y + h / 2 - expected_y)
            if distance <= 12 and w <= 16 and h <= 20:
                candidates.append((distance, -proposal["score"], rank, proposal))
        if candidates:
            distance, _, rank, proposal = min(candidates)
            selected.append(
                {
                    "image_id": row["image_id"],
                    "source_frame_index": row["source_frame_index"],
                    "status": "provisional_ball_box",
                    "proposal_rank": rank,
                    "bbox": proposal["bbox"],
                    "detector_score": proposal["score"],
                    "anchor_distance_pixels": distance,
                }
            )
        else:
            selected.append(
                {
                    "image_id": row["image_id"],
                    "source_frame_index": row["source_frame_index"],
                    "status": "uncertain_no_box",
                    "bbox": None,
                }
            )
    _write_json_atomic(
        args.output,
        {
            "schema_version": "1.0",
            "annotation_status": "assistant_provisional_user_approval_required",
            "method": "visually checked sparse anchors plus adjacent detector boxes, no synthetic boxes",
            "training_admitted": False,
            "anchor_centers": ANCHORS,
            "rows": selected,
        },
    )
    print(
        f"Provisional visible boxes: {sum(row['bbox'] is not None for row in selected)}/{len(selected)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
