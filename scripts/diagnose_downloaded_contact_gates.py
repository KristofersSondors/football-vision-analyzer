"""Development-only error staging AFTER fixed candidate proposals exist."""

from pathlib import Path

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "outputs/experiments/downloaded-contact-69-ranked-20261027-v1"


def main():
    coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    truth = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    requests = read_json(EXPERIMENT / "contact-box-scores.json")
    cases = []
    for im in coco["images"]:
        if im.get("ball_visibility") != "visible_partial":
            continue
        matches = []
        for direction, plans in requests.items():
            request = plans.get(str(im["source_frame_index"]))
            if request:
                for view in request["views"]:
                    for p, a, b in zip(view["proposals"], view["old_scores"], view["partial_scores"], strict=True):
                        if box_iou(p["bbox"], truth[im["id"]]) >= .5:
                            support = max((q["score"] for q in view["trained_detail_witness"] if box_iou(p["bbox"], q["bbox"]) >= .25), default=0.)
                            matches.append({"direction": direction, "size": view["size"], "output_score": p["score"],
                                "paint_verifier": a, "context_verifier": b, "fixed_witness": support})
        cases.append({"frame_index": im["source_frame_index"], "matches": matches})
    _write_json_atomic(EXPERIMENT / "partial-staged-diagnostic.json", {"cases": cases,
        "limits": "Reused validation diagnosis only. GT used only to identify fixed model errors, never for training, crop-search centers or candidate selection."})
    for case in cases:
        print(case["frame_index"], [tuple(round(m[k], 3) for k in ("output_score", "paint_verifier", "context_verifier", "fixed_witness")) for m in case["matches"]], flush=True)


if __name__ == "__main__":
    main()
