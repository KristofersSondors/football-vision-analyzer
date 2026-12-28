"""Truth-based false-object audit; never used to filter runtime detections.

In particular, a genuine stationary ball on a penalty mark remains a true ball.
This audit distinguishes a detector marking the paint from the ball occupying
the same image region. Missing ball annotations must be reviewed before use.
"""

from collections import Counter, defaultdict

from football_vision.detection.confirmed_recovery import box_iou


def audit_ball_confusers(coco, predictions, confusers, *, ball_iou=0.5, confuser_iou=0.2):
    """Classify unmatched predictions by overlap with independently labelled objects.

    ``confusers`` entries contain image_id, bbox (xywh), and kind. Counts refer
    to false detections, not all detections near a painted landmark. Each truth
    ball is matched at most once. Geometry alone does not establish causal error.
    """
    truth = defaultdict(list)
    hazards = defaultdict(list)
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        truth[annotation["image_id"]].append(annotation["bbox"])
    for item in confusers:
        hazards[item["image_id"]].append(item)
    for prediction in predictions:
        by_image[prediction["image_id"]].append(prediction)
    counts = Counter()
    rows = []
    for image in coco["images"]:
        iid = image["id"]
        unmatched = set(range(len(truth[iid])))
        for prediction in sorted(by_image[iid], key=lambda p: -p["score"]):
            overlaps = [(box_iou(prediction["bbox"], truth[iid][idx]), idx) for idx in unmatched]
            best = max(overlaps, default=(0.0, -1))
            if best[0] >= ball_iou:
                unmatched.remove(best[1])
                continue
            matches = [
                item
                for item in hazards[iid]
                if box_iou(prediction["bbox"], item["bbox"]) >= confuser_iou
            ]
            kinds = sorted({item["kind"] for item in matches})
            counts.update(kinds or ["other_or_unlabelled"])
            rows.append({"image_id": iid, "prediction": prediction, "overlaps": kinds})
    return {
        "false_object_overlap_counts": dict(counts),
        "false_detections": rows,
        "note": "Overlap is a diagnostic association, not proof of causal identity confusion.",
    }


def summarize_published_box_matches(coco, predictions, *, iou_threshold=0.5):
    """Screen external boxes without inventing reviewed visibility or active identity."""
    truth = defaultdict(list)
    proposed = defaultdict(list)
    for a in coco["annotations"]:
        truth[a["image_id"]].append(a["bbox"])
    for p in predictions:
        proposed[p["image_id"]].append(p)
    matched = extra = missing = 0
    for im in coco["images"]:
        iid = im["id"]
        remaining = set(range(len(truth[iid])))
        for p in sorted(proposed[iid], key=lambda p: -p["score"]):
            best = max(
                ((box_iou(p["bbox"], truth[iid][j]), j) for j in remaining), default=(0.0, -1)
            )
            if best[0] >= iou_threshold:
                matched += 1
                remaining.remove(best[1])
            else:
                extra += 1
        missing += len(remaining)
    return {
        "publisher_box_matches": matched,
        "unmatched_predictions": extra,
        "unmatched_publisher_boxes": missing,
        "published_box_recall": matched / (matched + missing) if matched + missing else None,
        "labels_unverified": True,
    }
