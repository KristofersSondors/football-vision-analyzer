"""Opt-in same-frame three-observation evidence; no synthetic box or score.

Two strong native scales from the output checkpoint plus one independently
loaded checkpoint observation. Checkpoints are correlated learned evidence,
NOT independent probabilities. The caller binds checkpoints and image pixels.
"""

from math import isfinite

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.native_contact import filter_native_view


def three_observation_views(views, *, last_box, output_checkpoint, witness_checkpoint):
    """Return extra qualified observations, preserving exact detector boxes.

    Each view has output proposals and paint/partial scores, witness proposals
    and their OWN paint/partial scores. Both output scales must score >=.74,
    agree at IoU>=.5 and pass both classifiers. A separate checkpoint must score
    >=.5 at IoU>=.5 and pass both classifiers on its actual box. It may come from
    either scale of THIS frame, never another frame or a motion prediction.

    ``last_box=None`` explicitly bypasses size for a spatial confuser screen;
    it does not create a fake motion anchor or establish track identity.
    """
    if not output_checkpoint or not witness_checkpoint or output_checkpoint == witness_checkpoint:
        raise ValueError("Two distinct hash-bound checkpoints required")
    if len(views) != 2 or {v["size"] for v in views} != {320, 640}:
        raise ValueError("Two actual native320/640 views required")
    if last_box is not None and (len(last_box) != 4 or not all(isfinite(v) for v in last_box) or min(last_box[2:]) <= 0):
        raise ValueError("Invalid last observed box")
    frames = set()
    output, witness = [], []
    for view in views:
        outputs = []
        for row, paint, partial in zip(view["proposals"], view["old_scores"], view["partial_scores"], strict=True):
            frames.add(row["image_id"])
            b = row["bbox"]
            if (len(b) != 4 or not all(isfinite(v) for v in b) or min(b[2:]) <= 0
                    or not all(isfinite(v) and 0 <= v <= 1 for v in (row["score"], paint, partial))):
                raise ValueError("Invalid actual detector observation")
            if row["score"] >= .74 and paint >= .5 and partial >= .5 and row.get("role") != "spare_ball":
                outputs.append((row, paint, partial))
        output.append(outputs)
        for row, paint, partial in zip(view["trained_detail_witness"], view["witness_old_scores"], view["witness_partial_scores"], strict=True):
            frames.add(row["image_id"])
            b = row["bbox"]
            if (len(b) != 4 or not all(isfinite(v) for v in b) or min(b[2:]) <= 0
                    or not all(isfinite(v) and 0 <= v <= 1 for v in (row["score"], paint, partial))):
                raise ValueError("Invalid actual witness observation")
            if row["score"] >= .5 and paint >= .5 and partial >= .5 and row.get("role") != "spare_ball":
                witness.append((row, paint, partial, view["size"]))
    if len(frames) > 1:
        raise ValueError("Cross-frame witness pooling is forbidden")
    pairs = [(a, b) for a in output[0] for b in output[1] if box_iou(a[0]["bbox"], b[0]["bbox"]) >= .5]
    # A stronger score must not choose between genuinely different balls/boots.
    if any(box_iou(a[0][0]["bbox"], b[0][0]["bbox"]) < .25 for a in pairs for b in pairs):
        return [[], []]
    result = [[], []]
    for pair in pairs:
        for index, (row, paint, partial) in enumerate(pair):
            matches = [w for w in witness if box_iou(row["bbox"], w[0]["bbox"]) >= .5]
            if not matches:
                continue
            actual, wp, wc, size = max(matches, key=lambda w: w[0]["score"])
            if last_box is not None:
                area = actual["bbox"][2] * actual["bbox"][3]
                if not .2 <= area / (last_box[2] * last_box[3]) <= 2:
                    continue
            # No anchor is manufactured when explicitly testing image gates.
            geometry = last_box if last_box is not None else row["bbox"]
            passed = filter_native_view([row], [actual], last_box=geometry, old_scores=[paint], partial_scores=[partial])
            for item in passed:
                item["three_observation_evidence"] = {"same_frame": True,
                    "output_checkpoint": output_checkpoint, "witness_checkpoint": witness_checkpoint,
                    "output_scales_minimum_score": min(p[0]["score"] for p in pair),
                    "witness_native_size": size, "witness_score": actual["score"], "witness_bbox": actual["bbox"],
                    "witness_paint_score": wp, "witness_partial_score": wc,
                    "position_interpolated": False, "confidence_changed": False}
                if not any(p["bbox"] == item["bbox"] and p["score"] == item["score"] for p in result[index]):
                    result[index].append(item)
    return result
