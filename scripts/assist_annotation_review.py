from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _polygons_by_image(entries: list[dict]) -> dict[int, np.ndarray]:
    result = {}
    for entry in entries:
        polygon = np.asarray(entry["points"], dtype=np.float32)
        for image_id in entry["image_ids"]:
            result[int(image_id)] = polygon
    return result


def _inside(polygon: np.ndarray | None, point: tuple[float, float]) -> bool:
    return polygon is not None and cv2.pointPolygonTest(polygon, point, False) >= 0


def _appearance_fractions(frame: np.ndarray, bbox: list[float]) -> tuple[float, float]:
    x, y, width, height = bbox
    x1 = max(0, round(x + width * 0.18))
    x2 = min(frame.shape[1], round(x + width * 0.82))
    y1 = max(0, round(y + height * 0.08))
    y2 = min(frame.shape[0], round(y + height * 0.62))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = (hsv[..., 0] >= 18) & (hsv[..., 0] <= 38) & (hsv[..., 1] >= 80)
    dark = hsv[..., 2] <= 75
    return float(yellow.mean()), float(dark.mean())


def main() -> int:
    parser = argparse.ArgumentParser(description="Conservatively clean a football-role pilot")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    fields = _polygons_by_image(policy["field_polygons"])
    goals = _polygons_by_image(policy["goalkeeper_zones"])
    images = {item["id"]: item for item in data["images"]}
    frames = {}
    corrected = []
    removed = 0
    role_counts = {"outfield_player": 0, "goalkeeper": 0, "referee": 0}

    referee_candidates: dict[int, list[dict]] = {}
    goalkeeper_candidates: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        image = images[annotation["image_id"]]
        width, height = image["width"], image["height"]
        x, y, box_width, box_height = annotation["bbox"]
        foot = ((x + box_width / 2) / width, (y + box_height) / height)
        if not _inside(fields.get(image["id"]), foot):
            removed += 1
            continue

        if image["id"] not in frames:
            frames[image["id"]] = cv2.imread(str(args.images / image["file_name"]))
        frame = frames[image["id"]]
        if frame is None:
            raise RuntimeError(f"Could not read {image['file_name']}")
        yellow_fraction, dark_fraction = _appearance_fractions(frame, annotation["bbox"])

        in_goal_zone = _inside(goals.get(image["id"]), foot)
        category_id = 1
        role_source = "on_pitch_generic_person"

        item = dict(annotation)
        item["id"] = len(corrected) + 1
        item["category_id"] = category_id
        item["review_source"] = role_source
        item["yellow_pixel_fraction"] = yellow_fraction
        item["dark_pixel_fraction"] = dark_fraction
        item["inside_goalkeeper_zone"] = in_goal_zone
        corrected.append(item)
        if yellow_fraction >= policy["yellow_pixel_fraction"]:
            referee_candidates.setdefault(image["id"], []).append(item)
        if in_goal_zone and dark_fraction >= policy["dark_pixel_fraction"]:
            goalkeeper_candidates.setdefault(image["id"], []).append(item)

    for image_id in policy.get("referee_image_ids", []):
        candidates = referee_candidates.get(image_id, [])
        if candidates:
            referee = max(candidates, key=lambda item: item["yellow_pixel_fraction"])
            referee["category_id"] = 3
            referee["review_source"] = "yellow_kit_candidate"

    for image_id, candidates in goalkeeper_candidates.items():
        non_referees = [item for item in candidates if item["category_id"] != 3]
        if non_referees:
            goalkeeper = max(non_referees, key=lambda item: item["dark_pixel_fraction"])
            goalkeeper["category_id"] = 2
            goalkeeper["review_source"] = "dark_kit_goal_zone_candidate"

    for item in corrected:
        role_counts[{1: "outfield_player", 2: "goalkeeper", 3: "referee"}[
            item["category_id"]
        ]] += 1

    data["annotations"] = corrected
    data.setdefault("info", {})["annotation_status"] = "assisted_review_pending"
    data["info"]["review_policy"] = str(args.policy.resolve())
    data["info"]["review_warning"] = (
        "Geometry and color assisted only; manual box, missed-instance, and role review still required"
    )
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"kept": len(corrected), "removed": removed, **role_counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
