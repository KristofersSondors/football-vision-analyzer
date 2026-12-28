"""Read-only surrounding-frame evidence for ambiguous publisher-negative labels."""

import json
from collections import defaultdict

import cv2
import numpy as np
from stage_soccersum_evaluation import DEST, OUT

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    data = DEST / "coco/valid"
    coco = json.loads((data / "_annotations.coco.json").read_text())
    cohort = json.loads((OUT / "label-audit/cohort.json").read_text())
    targets = {
        row["image"]["id"] for row in cohort["images"] if "published_negative" in row["scenarios"]
    }
    groups = defaultdict(list)
    balls = defaultdict(list)
    for im in coco["images"]:
        groups[im["source_sequence"]].append(im)
    for a in coco["annotations"]:
        balls[a["image_id"]].append(a["bbox"])
    output = OUT / "negative-context-v1"
    output.mkdir(exist_ok=False)
    evidence = []
    for images in groups.values():
        images.sort(key=lambda im: im["source_frame_index"])
        for idx, im in enumerate(images):
            if im["id"] not in targets:
                continue
            neighboring = images[max(0, idx - 2) : min(len(images), idx + 3)]
            panels = []
            for neighbor in neighboring:
                px = cv2.imread(str(data / neighbor["file_name"]))
                # Raw source pixels remain untouched; only the contextual copies
                # show publisher boxes, which can include wrong/spare balls.
                for box in balls[neighbor["id"]]:
                    x, y, w, h = box
                    cv2.rectangle(
                        px, (round(x), round(y)), (round(x + w), round(y + h)), (255, 200, 0), 1
                    )
                panel = np.full((390, 640, 3), 20, np.uint8)
                panel[30:] = cv2.resize(px, (640, 360))
                label = f"{'TARGET' if neighbor['id'] == im['id'] else 'context'} id={neighbor['id']} source-index={neighbor['source_frame_index']}"
                cv2.putText(
                    panel, label, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1
                )
                panels.append(panel)
            sheet = np.full((2 * 390, 3 * 640, 3), 20, np.uint8)
            for j, panel in enumerate(panels):
                sheet[j // 3 * 390 : (j // 3 + 1) * 390, j % 3 * 640 : (j % 3 + 1) * 640] = panel
            cv2.imwrite(str(output / f"context-{im['id']:03}.jpg"), sheet)
            evidence.append(
                {
                    "image_id": im["id"],
                    "source_sequence": im["source_sequence"],
                    "source_image_sha256": sha256_file(data / im["file_name"]),
                    "context_image_ids": [n["id"] for n in neighboring],
                    "decision": "unresolved",
                    "training_admitted": False,
                }
            )
    _write_json_atomic(
        output / "evidence.json",
        {
            "timing_unverified": True,
            "description": "Neighboring published stills, not a verified video timeline. Cyan boxes are unverified publisher ball boxes.",
            "frames": evidence,
        },
    )
    print(len(evidence), "context panels created without modifying labels")


if __name__ == "__main__":
    main()
