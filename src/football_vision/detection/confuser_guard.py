"""Experimental negative-evidence guard, not a static penalty-location blacklist."""

from collections import defaultdict
from copy import deepcopy
from math import isfinite

from football_vision.detection.confirmed_recovery import box_iou


def guard_ball_predictions(predictions, full_predictions, *, participants=None):
    """Reject only when crop, 1280-pass AND independent person context lack support.

    Crop verifier sigmoid >= .5 OR full-frame ball score >= .5 with IoU >= .25
    retains the observed box and original confidence. The classifier scores are
    not calibrated probabilities. No field location, velocity or stationary flag
    is a rejection criterion. A real ball can occupy a penalty spot. Balls near
    detected participants' hands/feet are protected; this can also preserve a
    bad boot/head detection, so this is not a universal wrong-object solution.
    """
    full = defaultdict(list)
    people = defaultdict(list)
    for p in full_predictions:
        full[p["image_id"]].append(p)
    for p in participants or []:
        if p["score"] >= 0.35:
            people[p["image_id"]].append(p)
    accepted, rejected = [], []
    for original in predictions:
        score = original.get("crop_verifier_ball_score")
        if score is None or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("A finite crop-verifier score is required")
        confirmations = [
            p
            for p in full[original["image_id"]]
            if p["score"] >= 0.5 and box_iou(p["bbox"], original["bbox"]) >= 0.25
        ]
        item = deepcopy(original)
        x, y, w, h = original["bbox"]
        cx, cy = x + w / 2, y + h / 2
        nearby = False
        for person in people[original["image_id"]]:
            px, py, pw, ph = person["bbox"]
            if px - 0.5 * pw <= cx <= px + 1.5 * pw and py - 0.25 * ph <= cy <= py + 1.15 * ph:
                nearby = True
                break
        item["confuser_guard"] = {
            "policy": "crop-scale-or-participant-positive-v2",
            "high_resolution_confirmed": bool(confirmations),
            "participant_protected": nearby,
            "crop_threshold": 0.5,
            "scale_threshold": 0.5,
        }
        (accepted if score >= 0.5 or confirmations or nearby else rejected).append(item)
    return accepted, rejected
