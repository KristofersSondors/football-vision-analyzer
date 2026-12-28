"""Development-only staged error inspection of trained native proposals."""

from pathlib import Path

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/diagnostics/trained-native-partial-gates-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    truth = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    data = {}
    for name in ("trained-native-context-20261027-v1", "trained-native-context-epoch-aware-20261027-v2"):
        requests = read_json(ROOT / "outputs/experiments" / name / "native-scored-cache.json")
        cases = []
        for im in coco["images"]:
            if im.get("ball_visibility") != "visible_partial":
                continue
            frame, box = im["source_frame_index"], truth[im["id"]]
            matches = []
            for direction, plans in requests.items():
                request = plans.get(str(frame))
                if not request:
                    continue
                for v in request["views"]:
                    for p, old, partial in zip(v["proposals"], v["old_scores"], v["partial_scores"], strict=True):
                        if box_iou(box, p["bbox"]) >= .5:
                            support = max((s["score"] for s in v["old_support"] if box_iou(p["bbox"], s["bbox"]) >= .25), default=0.)
                            matches.append({"direction": direction, "view": v["size"], "detector": p["score"],
                                "paint_verifier": old, "context_verifier": partial, "contact_witness": support})
            cases.append({"frame_index": frame, "matches": matches})
        data[name] = cases
    _write_json_atomic(OUT / "report.json", {"experiments": data,
        "limits": "Truth used only to diagnose fixed proposals on development data; no training or runtime search uses these coordinates."})
    for name, cases in data.items():
        print(name, flush=True)
        for row in cases:
            print(row["frame_index"], [tuple(round(m[k], 3) for k in ("detector", "paint_verifier", "context_verifier", "contact_witness"))
                for m in row["matches"]], flush=True)


if __name__ == "__main__":
    main()
