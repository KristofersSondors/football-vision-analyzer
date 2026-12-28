"""Development-only screen: require independent-checkpoint recovery support.

Labels are used only in the final metric computation, never in selection.
The primary detector's threshold and outputs remain unchanged.
"""

import copy
import json

from probe_goal_agreement import DATA, OUT, ROOT, load, overlap

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic


def main():
    coco = json.loads(DATA.read_text())
    primary = load(
        ROOT
        / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
    )
    zoom = load(OUT / "focused-external-tiled-896/predictions.coco.json")
    full = load(OUT / "focused-external-1280/predictions.coco.json")
    rows = []
    for name in [
        "candidate-external-896-sweep",
        "candidate-external-1280-sweep",
        "candidate-external-tiled-896-sweep",
    ]:
        independent = load(
            ROOT / "outputs/training-experiments/hf-clip-group-v1" / name / "predictions.coco.json"
        )
        for threshold in [0.3, 0.5, 0.6, 0.74]:
            for support_threshold in [0.05, 0.2, 0.4]:
                for box_mode in ["mean", "independent", "three_mean"]:
                    selected = []
                    for im in coco["images"]:
                        iid = im["id"]
                        first = [p for p in primary[iid] if p["score"] >= 0.5]
                        if first:
                            selected.extend(first)
                            continue
                        choices = [p for p in zoom[iid] if p["score"] >= threshold]
                        if not choices:
                            continue
                        candidate = copy.deepcopy(choices[0])
                        supports = [
                            p
                            for p in full[iid]
                            if p["score"] >= 0.05 and overlap(candidate["bbox"], p["bbox"]) >= 0.25
                        ]
                        witnesses = [
                            p
                            for p in independent[iid]
                            if p["score"] >= support_threshold
                            and overlap(candidate["bbox"], p["bbox"]) >= 0.25
                        ]
                        if not supports or not witnesses:
                            continue
                        support = max(supports, key=lambda p: overlap(candidate["bbox"], p["bbox"]))
                        witness = max(
                            witnesses, key=lambda p: overlap(candidate["bbox"], p["bbox"])
                        )
                        if box_mode == "mean":
                            candidate["bbox"] = [
                                (a + b) / 2 for a, b in zip(candidate["bbox"], support["bbox"])
                            ]
                        elif box_mode == "independent":
                            candidate["bbox"] = witness["bbox"]
                        else:
                            candidate["bbox"] = [
                                (a + b + c) / 3
                                for a, b, c in zip(
                                    candidate["bbox"], support["bbox"], witness["bbox"]
                                )
                            ]
                        selected.append(candidate)
                    metric = evaluate_ball_predictions(
                        coco, selected, thresholds=[0.01], iou_threshold=0.5
                    )["best"]
                    row = {
                        "checkpoint_pass": name,
                        "zoom_threshold": threshold,
                        "support_threshold": support_threshold,
                        "box_mode": box_mode,
                        "tp": metric["true_positives"],
                        "fp": metric["false_positives"],
                        "fn": metric["false_negatives"],
                    }
                    rows.append(row)
                    if row["tp"] >= 129 and row["fp"] <= 9:
                        _write_json_atomic(
                            OUT / f"cross-checkpoint-{len(rows)}.predictions.json", selected
                        )
    _write_json_atomic(
        OUT / "cross-checkpoint-screen.json", {"development_only": True, "rows": rows}
    )
    print(json.dumps(sorted(rows, key=lambda r: (r["fp"] > 9, -r["tp"], r["fp"]))[:15], indent=2))


if __name__ == "__main__":
    main()
