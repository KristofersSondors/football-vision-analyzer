"""Component-level development diagnosis; truth is never used for runtime search."""

from pathlib import Path

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/diagnostics/remaining-native-partials-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    labels = ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json"
    coco = read_json(labels)
    truth = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    final = ROOT / "outputs/experiments/native-boundary-guard-20261027-v2"
    frames = {}
    for row in read_json(ROOT / "outputs/experiments/native-contact-video-20261026-v1/crop-evidence.json"):
        frames.setdefault(row["frame_index"], []).append(dict(row, direction="forward"))
    for request in read_json(ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1/reverse-crop-evidence.json"):
        for row in request["views"]:
            frames.setdefault(request["frame_index"], []).append(dict(row, direction="reverse"))
    candidates = {p["frame_index"]: p for p in read_json(final / "candidates.json")}
    import json

    tracked = {}
    for line in (final / "detections.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["label"] == "ball" and row.get("track_id") is not None:
            b = row["bbox"]
            tracked[row["frame_index"]] = [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]
    report = []
    for im in coco["images"]:
        if im.get("ball_visibility") != "visible_partial":
            continue
        frame, box = im["source_frame_index"], truth[im["id"]]
        observations = []
        for view in frames.get(frame, []):
            for p, old, partial in zip(view["proposals"], view["old_scores"], view["partial_scores"], strict=True):
                if box_iou(p["bbox"], box) >= .5:
                    support = max((q["score"] for q in view["support"] if box_iou(p["bbox"], q["bbox"]) >= .25), default=0.)
                    observations.append({"direction": view["direction"], "window": view["size"],
                        "score": p["score"], "old_paint_verifier": old, "partial_verifier": partial,
                        "contact_checkpoint_support": support})
        matched = frame in tracked and box_iou(tracked[frame], box) >= .5
        c = candidates.get(frame)
        if matched:
            reason = "matched"
        elif not frames.get(frame):
            reason = "no_bounded_native_search_window"
        elif not observations:
            reason = "no_matching_detail_proposal_above_cached_0.35"
        elif not any(o["old_paint_verifier"] >= .5 and o["partial_verifier"] >= .5 and o["contact_checkpoint_support"] >= .5 for o in observations):
            reason = "checkpoint_or_crop_verifier_gate"
        elif c is None:
            reason = "two_scale_motion_or_ambiguity_gate"
        elif not c["on_field"]:
            reason = "field_gate"
        elif c["score"] < (.74 if c["foot_zone"] else .6):
            reason = "unchanged_contact_confidence_floor"
        else:
            reason = "strict_temporal_association"
        report.append({"image_id": im["id"], "frame_index": frame, "matched": matched, "reason": reason,
            "matching_cached_observations": observations, "runtime_candidate": c})
    from collections import Counter

    result = {"annotation_sha256": sha256_file(labels), "partial_cases": report,
        "counts": dict(Counter(r["reason"] for r in report)), "training_started": False,
        "limits": "Reused development diagnostic. Truth used only to classify existing model errors, never to place search windows, train on validation or modify labels."}
    _write_json_atomic(OUT / "report.json", result)
    print(result["counts"], flush=True)
    print([(r["frame_index"], r["reason"]) for r in report], flush=True)


if __name__ == "__main__":
    main()
