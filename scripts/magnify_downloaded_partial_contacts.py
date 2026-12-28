"""Pixel-preserving 4x clean magnifiers; no filters or generated ball pixels."""

from collections import defaultdict

import cv2
import numpy as np
from mine_downloaded_partial_neighbors import OUT

from football_vision.training.dashboard import read_json


def main():
    grouped = defaultdict(list)
    for row in read_json(OUT / "discovery.json")["records"]:
        grouped[row["event_id"]].append(row)
    target = OUT / "magnified"
    target.mkdir(exist_ok=False)
    for event, rows in grouped.items():
        tiles = []
        for row in rows:
            image = cv2.imread(str(OUT / "images" / row["file_name"]))
            if not row["proposals"]:
                continue
            x, y, w, h = row["proposals"][0]["bbox"]
            sx = max(0, min(image.shape[1] - 96, round(x + w / 2 - 48)))
            sy = max(0, min(image.shape[0] - 96, round(y + h / 2 - 48)))
            tile = np.full((434, 384, 3), 20, np.uint8)
            tile[30:414] = cv2.resize(image[sy:sy + 96, sx:sx + 96], (384, 384), interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile, f"ID{row['id']} {row['source_name']} {row['offset_seconds']:+.2f}s", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
            cv2.putText(tile, f"native origin {sx},{sy} | p1 center near middle", (4, 430), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
            tiles.append(tile)
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * ((-len(tiles)) % 3)
            cv2.imwrite(str(target / f"event-{event:03d}.png"), np.vstack([np.hstack(tiles[n:n + 3]) for n in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    main()
