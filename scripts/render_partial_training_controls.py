"""Inspection sheets for existing negative training crops; never edits labels."""

from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dashboard import read_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1/training-control-audit"


def main():
    OUT.mkdir(exist_ok=False)
    records = read_json(OUT.parent / "training-provenance.json")["entries"]
    negatives = {r["image_id"]: r for r in records if r["group"] == "kit_boot"}
    panels = []
    for identifier, row in negatives.items():
        image = cv2.imread(str(ROOT / "data/processed/football-ball-balanced-100-crops-v1/train" / row["file_name"]))
        panel = np.full((260, 260, 3), 22, np.uint8)
        panel[30:250, 10:230] = cv2.resize(image, (220, 220), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, f"Training negative {identifier}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        panels.append(panel)
    for start in range(0, len(panels), 16):
        batch = panels[start:start + 16]
        batch += [np.full((260, 260, 3), 22, np.uint8)] * (16 - len(batch))
        sheet = np.vstack([np.hstack(batch[i:i + 4]) for i in range(0, 16, 4)])
        cv2.imwrite(str(OUT / f"negative-sheet-{start // 16 + 1}.png"), sheet)


if __name__ == "__main__":
    main()
