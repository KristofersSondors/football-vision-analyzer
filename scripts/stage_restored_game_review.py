"""Stage explicit native-pixel choices for human review, never automatic training."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from discover_restored_full_games import OUT as COARSE
from mine_restored_contact_sequences import OUT as SEQUENCES

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/annotations/restored-games-contact-100-20261027-v1"
GROUPS = [
    ([3, 4, 5, 6, 7, 85, 86, 87, 88, 89, 90, 91], "visible_partial", "keeper_hands"),
    ([13, 15, 17, 18, 19, 21, 24, 25, 26, 43, 45, 46, 48, 49, 57, 58,
      105, 124, 125, 126, 130], "visible_partial", "feet_contact"),
    ([50, 51, 52, 53, 54, 56, 66, 70, 99, 100, 101, 103, 104, 117, 118],
     "visible_partial", "body_overlap"),
    ([8, 9, 10, 11, 12, 16, 20, 22, 23, 27, 59, 60, 62, 63, 67, 68, 69,
      74, 77, 78, 81, 82, 113, 114, 115, 116, 120, 123, 127, 129, 133, 134, 135, 136],
     "visible_clear", "feet_contact"),
    ([29, 32, 35], "visible_stationary", "feet_contact"),
    ([14, 106, 107, 108, 110], "visible_blurred", "unknown"),
]
SECOND_PROPOSAL = {50, 99, 108}
RESTART_EVENTS = {1, 5, 7, 13}


def geometry_tile(pixels, bbox, title):
    tile = np.full((282, 480, 3), 18, np.uint8)
    cv2.putText(tile, title, (4, 21), 0, .44, (255, 255, 255), 1)
    if bbox:
        x, y, w, h = bbox
        side = min(96, *pixels.shape[:2])
        left = max(0, min(pixels.shape[1] - side, round(x + w / 2 - side / 2)))
        top = max(0, min(pixels.shape[0] - side, round(y + h / 2 - side / 2)))
        clean = pixels[top:top + side, left:left + side].copy()
        boxed = clean.copy()
        cv2.rectangle(boxed, (round(x - left), round(y - top)),
                      (round(x + w - left), round(y + h - top)), (255, 0, 255), 1)
    else:
        clean, boxed = pixels, pixels
    tile[30:270, :240] = cv2.resize(clean, (240, 240), interpolation=cv2.INTER_NEAREST)
    tile[30:270, 240:] = cv2.resize(boxed, (240, 240), interpolation=cv2.INTER_NEAREST)
    return tile


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "images").mkdir()
    (OUT / "geometry").mkdir()
    records = {r["id"]: r for r in read_json(SEQUENCES / "discovery.json")["records"]}
    choices = {i: (v, c) for ids, v, c in GROUPS for i in ids}
    if len(choices) != sum(len(ids) for ids, _, _ in GROUPS) or len(choices) != 90:
        raise ValueError("Expected90 distinct visually selected ball frames")
    images, drafts, evidence, tiles = [], {}, [], []
    for idx, (visibility, context) in sorted(choices.items()):
        row = records[idx]
        proposal = next(p for p in row["proposals"] if p["number"] == (2 if idx in SECOND_PROPOSAL else 1))
        path = SEQUENCES / "images" / row["file_name"]
        if sha256_file(path) != row["image_sha256"]:
            raise ValueError("Changed native evidence")
        pixels = cv2.imread(str(path))
        x, y, w, h = proposal["bbox"]
        side = 320
        left = max(0, min(pixels.shape[1] - side, round(x + w / 2 - side / 2)))
        top = max(0, min(pixels.shape[0] - side, round(y + h / 2 - side / 2)))
        if not (left <= x < x + w <= left + side and top <= y < y + h <= top + side):
            raise ValueError("Crop would truncate actual box")
        crop = pixels[top:top + side, left:left + side]
        filename = f"sequence-{idx:03d}-{row['source_name']}-f{row['frame_index']:08d}.png"
        cv2.imwrite(str(OUT / "images" / filename), crop)
        bbox = [round(x - left, 3), round(y - top, 3), round(w, 3), round(h, 3)]
        iid = len(images) + 1
        image = {"id": iid, "file_name": filename, "width": side, "height": side,
            "source_video": row["source_video"], "source_sha256": row["source_sha256"],
            "parent_source_sha256": row["source_sha256"], "source_match_id": row["source_match_id"],
            "source_frame_index": row["frame_index"], "source_timestamp_seconds": row["timestamp_seconds"],
            "parent_source_frame_index": row["frame_index"], "parent_source_timestamp_seconds": row["timestamp_seconds"],
            "source_crop_xywh": [row["crop_xywh"][0] + left, row["crop_xywh"][1] + top, side, side],
            "frame_coordinate_system": "verified_full_original_video", "event_id": row["event_id"],
            "sequence_discovery_id": idx, "sampling_parent_key": f"restored-game-contact-event-{row['event_id']}",
            "ball_visibility": "unreviewed", "training_admitted": False, "human_reviewed": False}
        images.append(image)
        drafts[str(iid)] = {"visibility": visibility, "bbox": bbox,
            "ball_context": context, "play_state": "restart" if row["event_id"] in RESTART_EVENTS else "in_play",
            "source_annotation_id": None,
            "reason": "Assistant inspected clean native pixels and surrounding frames, then selected this actual ball and visibility. Check exact rectangle and decision. Not approved for training until you save."}
        evidence.append({"review_id": iid, "sequence_id": idx, "selected_proposal": proposal["number"],
            "bbox": bbox, "visibility": visibility, "context": context,
            "image_sha256": sha256_file(OUT / "images" / filename), "source_crop_xywh": image["source_crop_xywh"],
            "source_frame": row["frame_index"], "source_sha256": row["source_sha256"],
            "event_id": row["event_id"], "training_admitted": False})
        tiles.append(geometry_tile(crop, bbox, f"review{iid} seq{idx} {visibility}"))
    coarse = {r["id"]: r for r in read_json(COARSE / "discovery.json")["records"]}
    config = read_json(ROOT / "configs/annotation/restored-games-contact-discovery-20261027-v1.json")
    for choice in config["hard_negative_candidates"]:
        row = coarse[choice["discovery_id"]]
        p = next(p for p in row["proposals"] if p["number"] == choice["proposal"])
        cap = cv2.VideoCapture(row["source_video"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, row["frame_index"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError("Cannot decode hard-negative evidence")
        x, y, w, h = p["bbox"]
        side = max(64, round(max(w, h) + 24))
        left = max(0, min(frame.shape[1] - side, round(x + w / 2 - side / 2)))
        top = max(0, min(frame.shape[0] - side, round(y + h / 2 - side / 2)))
        crop = frame[top:top + side, left:left + side]
        filename = f"confuser-{row['id']:03d}-p{p['number']}.png"
        cv2.imwrite(str(OUT / "images" / filename), crop)
        iid = len(images) + 1
        images.append({"id": iid, "file_name": filename, "width": side, "height": side,
            "source_video": row["source_video"], "source_sha256": row["source_sha256"],
            "parent_source_sha256": row["source_sha256"], "source_match_id": row["source_match_id"],
            "source_frame_index": row["frame_index"], "source_timestamp_seconds": row["timestamp_seconds"],
            "parent_source_frame_index": row["frame_index"], "parent_source_timestamp_seconds": row["timestamp_seconds"],
            "source_crop_xywh": [left, top, side, side], "detector_background_crop": True,
            "decision_scope": "native_crop_only_not_full_match_visibility",
            "ball_visibility": "unreviewed", "training_admitted": False, "human_reviewed": False})
        drafts[str(iid)] = {"visibility": "out_of_frame", "bbox": None, "ball_context": "unknown",
            "play_state": "unknown", "source_annotation_id": None,
            "reason": "Hard-negative CROP: this patch contains a boot, hand, glove or clothing, not a football. Outside picture refers ONLY to this crop, not to the full video. If any real football is visible here, draw it instead."}
        evidence.append({"review_id": iid, "coarse_discovery_id": row["id"], "proposal": p["number"],
            "visibility": "out_of_frame", "bbox": None, "native_crop": [left, top, side, side],
            "image_sha256": sha256_file(OUT / "images" / filename), "training_admitted": False,
            "decision_scope": "native_crop_only_not_full_match_visibility"})
        tiles.append(geometry_tile(crop, None, f"review{iid} CROP-ONLY boot/hand control"))
    base = OUT / "annotations.coco.json"
    _write_json_atomic(base, {"info": {"annotation_task": "ball", "annotation_status": "unreviewed",
        "source_layout": "per_image", "intended_split": "train", "training_admitted": False,
        "description": "90 native ball crops and10 crop-only confusers, explicit assistant visual selections from restored originals. Neighbor views share event identity; not100 independent plays or an unseen evaluation."},
        "images": images, "annotations": [], "categories": [{"id": 1, "name": "ball"}]})
    _write_json_atomic(OUT / "review-drafts.json", {"schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(base), "author": "assistant_explicit_temporal_visual_inspection",
        "human_approved": False, "method": "Visual scene/crop/temporal triage, no confidence-only admission. Full and partly visible decisions are distinct; every frame has a choice.", "drafts": drafts})
    for start in range(0, len(tiles), 8):
        group = tiles[start:start + 8]
        group += [np.zeros_like(tiles[0])] * (8 - len(group))
        cv2.imwrite(str(OUT / "geometry" / f"page-{start // 8 + 1:02d}.png"),
                    np.vstack([np.hstack(group[j:j + 2]) for j in range(0, 8, 2)]))
    _write_json_atomic(OUT / "selection-evidence.json", {"selections": evidence,
        "counts": dict(Counter(d["visibility"] for d in drafts.values())),
        "source_counts": dict(Counter(im["source_match_id"] for im in images)),
        "positive_event_groups": len({im["event_id"] for im in images if "event_id" in im}),
        "geometry_check_pending": True, "training_admitted": False,
        "native_sequence_evidence_sha256": sha256_file(SEQUENCES / "discovery.json"),
        "limits": "All100 choices are drafts, not human labels.90 actual ball views are drawn from18 contact/control moments.10 negative labels describe crop-only absence, not the full source visibility. Ambiguous ball identity or poor fitting proposals were omitted, not silently labelled hidden."})
    session = BallAnnotationReviewStore(OUT).session_payload()
    print(session["progress"], flush=True)
    print(read_json(OUT / "selection-evidence.json")["counts"], flush=True)


if __name__ == "__main__":
    main()
