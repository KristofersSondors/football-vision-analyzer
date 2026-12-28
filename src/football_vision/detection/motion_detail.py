"""Causal, bounded two-scale recovery around recent OBSERVED ball positions.

Research option: no default pipeline changes, synthetic boxes or hidden-ball labels.
The predicted center chooses where to LOOK; output must be two actual same-frame
crop detections plus crop-classifier support. Cuts, stale anchors and ambiguity
stop recovery. A spare-ball role is never a valid anchor or candidate.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import hypot, isfinite

from football_vision.detection.confirmed_recovery import box_iou


def center(box):
    return box[0]+box[2]/2,box[1]+box[3]/2


@dataclass(frozen=True)
class MotionDetailPolicy:
    primary_floor: float = .5
    recovery_floor: float = .6
    scale_floor: float = .35
    crop_floor: float = .5
    agreement_iou: float = .25
    maximum_gap_seconds: float = .20
    maximum_radius_fraction: float = .035
    minimum_motion_history: int = 2


class MotionDetailRecovery:
    def __init__(self, width, height, *, policy=None):
        if width <= 0 or height <= 0:
            raise ValueError("Positive image dimensions required")
        self.width,self.height = width,height
        self.diagonal = hypot(width,height)
        self.policy = policy or MotionDetailPolicy()
        self.history = []
        self.last_call = None

    def reset(self):
        self.history.clear()

    def _target(self,timestamp):
        if len(self.history) < self.policy.minimum_motion_history:
            return None
        t,box = self.history[-1]
        age = timestamp-t
        if not 0 < age <= self.policy.maximum_gap_seconds:
            return None
        t0,box0 = self.history[-2]
        if not 0 < t-t0 <= self.policy.maximum_gap_seconds:
            return None
        x,y = center(box)
        x0,y0 = center(box0)
        vx,vy = (x-x0)/(t-t0),(y-y0)/(t-t0)
        predicted = (x+vx*age,y+vy*age)
        if not (0 <= predicted[0] < self.width and 0 <= predicted[1] < self.height):
            return None
        radius = min(self.diagonal*self.policy.maximum_radius_fraction,max(30.,3*max(box[2:])))
        return predicted,radius,box

    def _remember(self,timestamp,box):
        self.history.append((timestamp,list(box)))
        self.history = self.history[-2:]

    def update(self,primary,*,timestamp,observe_crops,cut=False,spare_boxes=()):
        """``observe_crops(center)`` returns native 320/640 observation lists.

        The callback must assign each observation its native frame-space bbox,
        actual detector score and separate crop_verifier_ball_score. No labels
        or future frames are accepted by this API. Primary output is preserved.
        """
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Finite nonnegative timestamp required")
        if self.last_call is not None and timestamp <= self.last_call:
            raise ValueError("Timestamps must strictly increase")
        self.last_call = timestamp
        if cut:
            self.reset()
        def permitted(row):
            b = row["bbox"]
            if (len(b) != 4 or not all(isfinite(v) for v in b) or min(b[2:]) <= 0
                    or not isfinite(row["score"]) or not 0 <= row["score"] <= 1):
                raise ValueError("Invalid observed detection")
            return row.get("role") != "spare_ball" and not any(box_iou(b,s) >= .25 for s in spare_boxes)
        first = [p for p in primary if permitted(p) and p["score"] >= self.policy.primary_floor]
        target = self._target(timestamp)
        if first:
            if target is not None:
                predicted,radius,_ = target
                nearby = [p for p in first if hypot(*(a-b for a,b in zip(center(p["bbox"]),predicted))) <= radius]
                anchor = max(nearby or first,key=lambda p:p["score"])
                if not nearby:
                    self.reset()
            else:
                if self.history and timestamp-self.history[-1][0] > self.policy.maximum_gap_seconds:
                    self.reset()
                anchor = max(first,key=lambda p:p["score"])
            self._remember(timestamp,anchor["bbox"])
            return deepcopy(first)
        if target is None:
            return []
        predicted,radius,last_box = target
        views = observe_crops(predicted)
        if len(views) != 2:
            raise ValueError("Exactly two crop views are required")
        choices = []
        for index,observations in enumerate(views):
            for candidate in observations:
                score = candidate.get("crop_verifier_ball_score")
                b = candidate["bbox"]
                if (not permitted(candidate) or candidate["score"] < self.policy.recovery_floor
                        or score is None or not isfinite(score) or not self.policy.crop_floor <= score <= 1
                        or not .25 <= max(b[2:])/max(last_box[2:]) <= 4):
                    continue
                distance = hypot(*(a-b for a,b in zip(center(b),predicted)))
                if distance > radius:
                    continue
                witnesses = [p for p in views[1-index] if permitted(p)
                    and p["score"] >= self.policy.scale_floor
                    and box_iou(b,p["bbox"]) >= self.policy.agreement_iou]
                if witnesses:
                    choices.append((distance,candidate,max(witnesses,key=lambda p:box_iou(b,p["bbox"]))))
        if not choices:
            return []
        # Motion defines where to look, not a subpixel confidence override.
        # Both scales can observe the SAME object with slightly different
        # centers; choosing the nearer, weaker box can wrongly fail a later
        # contact-confidence gate despite a valid stronger actual observation.
        choices.sort(key=lambda row:(-row[1]["score"],row[0]))
        _,candidate,witness = choices[0]
        # Distinct competing objects in the same search: abstain, don't pick one.
        if any(box_iou(candidate["bbox"],other[1]["bbox"]) < .1 for other in choices[1:]):
            return []
        result = deepcopy(candidate)
        result["motion_detail"] = {"observed":True,"estimated":False,"native_views":[320,640],
            "search_center":list(predicted),"radius":radius,"scale_witness_score":witness["score"]}
        # Recovered detections do not renew the original-primary gap budget.
        return [result]
