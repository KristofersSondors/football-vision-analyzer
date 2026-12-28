"""Check recovery consistency with neighboring actual observations (development only)."""

import json
import math
from collections import defaultdict

from probe_goal_agreement import DATA, OUT, ROOT, center, load, overlap

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic


def main():
    coco = json.loads(DATA.read_text())
    primary = load(
        ROOT
        / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
    )
    proposals = load(OUT / "field-consensus-False-mean-0.6.predictions.json")
    independent = load(
        ROOT
        / "outputs/training-experiments/hf-clip-group-v1/candidate-external-896-sweep/predictions.coco.json"
    )
    groups = defaultdict(list)
    for im in coco["images"]:
        groups[im["file_name"].split("-")[2].split("_")[0]].append(im)
    rows = []
    for radius in [1, 2, 3]:
        for distance_scale in [2, 4, 8]:
            for minimum_neighbors in [1, 2]:
                selected = []
                for images in groups.values():
                    images.sort(key=lambda im: im["source_frame_index"])
                    for idx, im in enumerate(images):
                        iid = im["id"]
                        first = [p for p in primary[iid] if p["score"] >= 0.5]
                        if first:
                            selected.extend(first)
                            continue
                        if not proposals[iid]:
                            continue
                        p = proposals[iid][0]
                        witnesses = [
                            q
                            for q in independent[iid]
                            if q["score"] >= 0.05 and overlap(p["bbox"], q["bbox"]) >= 0.25
                        ]
                        neighbors = 0
                        for j in range(max(0, idx - radius), min(len(images), idx + radius + 1)):
                            if j == idx:
                                continue
                            others = proposals[images[j]["id"]]
                            if any(
                                math.dist(center(p["bbox"]), center(q["bbox"]))
                                <= max(p["bbox"][2:]) * distance_scale * abs(idx - j)
                                for q in others
                            ):
                                neighbors += 1
                        if witnesses or neighbors >= minimum_neighbors:
                            selected.append(p)
                metric = evaluate_ball_predictions(
                    coco, selected, thresholds=[0.01], iou_threshold=0.5
                )["best"]
                row = {
                    "radius": radius,
                    "distance_scale": distance_scale,
                    "minimum_neighbors": minimum_neighbors,
                    "tp": metric["true_positives"],
                    "fp": metric["false_positives"],
                    "fn": metric["false_negatives"],
                }
                rows.append(row)
                if row["tp"] >= 129 and row["fp"] <= 9:
                    _write_json_atomic(
                        OUT
                        / f"recovery-context-{radius}-{distance_scale}-{minimum_neighbors}.predictions.json",
                        selected,
                    )
    _write_json_atomic(
        OUT / "recovery-context-screen.json", {"development_only": True, "rows": rows}
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
