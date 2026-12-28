"""Conservative same-frame detail recovery; opt-in, research-only, no label access.

Keep primary observations unchanged. Recover at most one ball in an empty frame,
requiring tile, second-scale and crop-classifier evidence. This is not an active-
ball/spare classifier; supplied spare detections and exclusion boxes fail closed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite

from football_vision.detection.confirmed_recovery import box_iou


@dataclass(frozen=True)
class DetailFallbackPolicy:
    primary_floor: float = .5
    detail_floor: float = .6
    support_floor: float = .05
    support_iou: float = .25
    crop_floor: float = .5

    def __post_init__(self):
        if any(not isfinite(v) or not 0 < v <= 1 for v in asdict(self).values()):
            raise ValueError("Policy values must be finite and in (0, 1]")


def _validate(predictions):
    for row in predictions:
        box = row.get("bbox", [])
        if (len(box) != 4 or not all(isfinite(x) for x in box)
                or box[2] <= 0 or box[3] <= 0
                or not isfinite(row["score"]) or not 0 <= row["score"] <= 1):
            raise ValueError("Invalid observed box or score")


DEFAULT_DETAIL_FALLBACK_POLICY = DetailFallbackPolicy()


def select_detail_fallback(primary, detail, support, *, allow_detail,
                           spare_boxes=(), policy=DEFAULT_DETAIL_FALLBACK_POLICY):
    """Select one frame; the caller supplies only image-derived gates, never GT.

    Details require ``crop_verifier_ball_score`` from the checksum-bound auxiliary
    model. A missing pitch gate rejects recovery but never alters primary output.
    All streams must refer to the same image. Box fusion averages two actual
    same-frame observations, not positions extrapolated through occlusion. The
    original detail confidence is retained and classifier scores stay separate.
    """
    _validate([*primary, *detail, *support])
    ids = {p["image_id"] for p in [*primary,*detail,*support]}
    if len(ids) > 1:
        raise ValueError("One image per fallback call is required")
    def is_spare(row):
        return row.get("role") == "spare_ball" or any(
            box_iou(row["bbox"], box) >= policy.support_iou for box in spare_boxes)
    kept = [deepcopy(p) for p in primary if p["score"] >= policy.primary_floor and not is_spare(p)]
    if kept:
        return kept
    if not allow_detail:
        return []
    choices = []
    for candidate in detail:
        crop_score = candidate.get("crop_verifier_ball_score")
        if (candidate["score"] < policy.detail_floor or is_spare(candidate)
                or crop_score is None or not isfinite(crop_score)
                or not policy.crop_floor <= crop_score <= 1):
            continue
        confirmations = [p for p in support if p["score"] >= policy.support_floor
                         and not is_spare(p)
                         and box_iou(candidate["bbox"], p["bbox"]) >= policy.support_iou]
        if confirmations:
            witness = max(confirmations,key=lambda p:box_iou(candidate["bbox"],p["bbox"]))
            choices.append((candidate,witness))
    if not choices:
        return []
    candidate,witness = max(choices,key=lambda pair:pair[0]["score"])
    result = deepcopy(candidate)
    result["bbox"] = [(a+b)/2 for a,b in zip(candidate["bbox"],witness["bbox"],strict=True)]
    if is_spare(result):
        return []
    result["detail_recovery"] = {"policy":"same-frame-detail-v1", "thresholds":asdict(policy),
        "original_detail_bbox":deepcopy(candidate["bbox"]),
        "support_bbox":deepcopy(witness["bbox"]), "support_score":witness["score"],
        "crop_score_is_probability":False, "temporal_estimate":False}
    return [result]


def select_corroborated_detail(primary, detail, support, witness, *, allow_detail,
                               spare_boxes=(), policy=DEFAULT_DETAIL_FALLBACK_POLICY):
    """V2 additionally requires a different checkpoint's same-frame observation.

    Witness floor/IoU use the existing support thresholds. A second checkpoint
    is corroboration, not a statistically independent test or an active-ball ID.
    """
    _validate(witness)
    ids = {p["image_id"] for p in [*primary,*detail,*support,*witness]}
    if len(ids) > 1:
        raise ValueError("One image per fallback call is required")
    supported_detail = [p for p in detail if any(
        q["score"] >= policy.support_floor and q.get("role") != "spare_ball"
        and box_iou(p["bbox"],q["bbox"]) >= policy.support_iou for q in witness)]
    result = select_detail_fallback(primary,supported_detail,support,allow_detail=allow_detail,
                                    spare_boxes=spare_boxes,policy=policy)
    if result and "detail_recovery" in result[0]:
        confirmations = [q for q in witness if q["score"] >= policy.support_floor
                         and q.get("role") != "spare_ball"
                         and box_iou(result[0]["bbox"],q["bbox"]) >= policy.support_iou]
        if not confirmations:
            return []
        best = max(confirmations,key=lambda q:box_iou(result[0]["bbox"],q["bbox"]))
        result[0]["detail_recovery"].update(policy="same-frame-detail-v2-corroborated",
            witness_bbox=deepcopy(best["bbox"]),witness_score=best["score"])
    return result


def select_unambiguous_corroborated_detail(primary, detail, support, witness, *, allow_detail,
                                           spare_boxes=(), policy=DEFAULT_DETAIL_FALLBACK_POLICY):
    """Abstain when two distinct objects independently pass every recovery check.

    Corroborated physical footballs need not be the active match ball. Never
    resolve multiple supported objects merely by choosing the highest score.
    """
    selected=select_corroborated_detail(primary,detail,support,witness,
        allow_detail=allow_detail,spare_boxes=spare_boxes,policy=policy)
    if not selected or "detail_recovery" not in selected[0]:
        return selected
    alternatives=[]
    for proposal in detail:
        alternatives.extend(select_corroborated_detail([], [proposal],support,witness,
            allow_detail=allow_detail,spare_boxes=spare_boxes,policy=policy))
    if any(box_iou(selected[0]["bbox"],p["bbox"])<policy.support_iou for p in alternatives):
        return []
    return selected
