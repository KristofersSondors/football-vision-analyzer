"""Stage individually selected ball boxes/decisions after assistant inspection.

No automatic threshold admission. These are explicit visual selections and still
require a final geometry check before any new immutable training snapshot.
"""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from mine_downloaded_partial_neighbors import OUT as DISC

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/annotations/downloaded-partial-contacts-20261027-v1"

# Every listed clean magnifier and its temporal sheet has been inspected. The
# number refers to the discovery frame, NOT to a confidence-selected label.
FEET = [73, 75, 78, 90, 93, 94, 95, 96, 179, 180, 181, 182, 191, 192, 203, 204]
BODY = [196, 207, 208]
KEEPER = list(range(103, 115)) + list(range(183, 189)) + [133, 134]
HANDS = [37, 40, 55, 56, 57, 209, 210]
CLEAR = [7, 8, 9, 16, 17, 18, 28, 29, 30, 74, 76, 77, 88, 89, 91, 92,
    127, 128, 129, 137, 138, 151, 156, 177, 189, 190, 193, 194, 199, 200, 201, 202]
BLURRED = [170, 195, 205, 206]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "images").mkdir()
    (OUT / "geometry").mkdir()
    groups = [(FEET, "visible_partial", "feet_contact"), (BODY, "visible_partial", "body_overlap"),
        (KEEPER, "visible_partial", "keeper_hands"), (HANDS, "visible_partial", "player_hands"),
        (CLEAR, "visible_clear", "unknown"), (BLURRED, "visible_blurred", "unknown")]
    choices = {idx: (visibility, context) for ids, visibility, context in groups for idx in ids}
    assert len(choices) == sum(len(ids) for ids, _, _ in groups)
    rows = {r["id"]: r for r in read_json(DISC / "discovery.json")["records"]}
    images, drafts, selected, tiles = [], {}, [], []
    for discovery_id, (visibility, context) in sorted(choices.items()):
        row = rows[discovery_id]
        source = DISC / "images" / row["file_name"]
        assert sha256_file(source) == row["image_sha256"]
        frame = cv2.imread(str(source))
        proposal = row["proposals"][0]
        x, y, w, h = proposal["bbox"]
        side = min(320, *frame.shape[:2])
        left = max(0, min(frame.shape[1] - side, round(x + w / 2 - side / 2)))
        top = max(0, min(frame.shape[0] - side, round(y + h / 2 - side / 2)))
        assert left <= x and top <= y and x + w <= left + side and y + h <= top + side
        pixels = frame[top:top + side, left:left + side]
        name = f"{row['source_name']}-event{row['event_id']:03d}-frame{row['frame_index']:07d}.png"
        cv2.imwrite(str(OUT / "images" / name), pixels)
        iid = len(images) + 1
        box = [round(x - left, 3), round(y - top, 3), round(w, 3), round(h, 3)]
        absolute_crop = [row["crop_xywh"][0] + left, row["crop_xywh"][1] + top, side, side]
        image = {"id": iid, "file_name": name, "width": side, "height": side,
            "source_frame_index": row["frame_index"], "source_timestamp_seconds": row["timestamp_seconds"],
            "parent_source_frame_index": row["frame_index"], "source_video": row["source_video"],
            "source_sha256": row["source_sha256"], "parent_source_sha256": row["source_sha256"],
            "source_match_id": row["source_match_id"], "source_crop_xywh": absolute_crop,
            "discovery_id": discovery_id, "event_id": row["event_id"], "ball_visibility": "unreviewed",
            "intended_split": "train", "human_reviewed": False, "training_admitted": False}
        # The amateur clip's parent match identity is already in training. Frame
        # indices deliberately remain clip-native: no unverified time offset.
        if row["source_name"] == "amateur":
            image["parent_source_sha256"] = "ad505e8e541370b5b8105dcc67c6d66cca1b38677cef11e8601eb2b811ec5ae3"
            image["frame_coordinate_system"] = "downloaded_60s_clip_native_not_full_match"
        images.append(image)
        play_state = "restart" if context == "player_hands" or discovery_id in (91, 92, 93, 94, 95, 96) else "unknown"
        drafts[str(iid)] = {"visibility": visibility, "bbox": box, "ball_context": context,
            "play_state": play_state, "source_annotation_id": None,
            "reason": "Assistant inspected the clean native pixels and neighboring frames, selected this actual ball box and visibility. Verify precise box/decision before human approval; not a confidence-only pseudo-label."}
        selected.append({**row, "review_image_id": iid, "visibility": visibility, "ball_context": context,
            "bbox": box, "absolute_crop_xywh": absolute_crop, "selected_proposal": 1,
            "source_evidence_sha256": row["image_sha256"], "image_sha256": sha256_file(OUT / "images" / name),
            "assistant_inspected": True, "human_reviewed": False, "training_admitted": False})
        # Clean tight native view plus exact-box view; all exported geometry is
        # inspected again rather than assuming the detector fits the full ball.
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        tight = max(48, min(128, round(max(w, h) * 3)))
        sx = max(0, min(side - tight, round(cx - tight / 2)))
        sy = max(0, min(side - tight, round(cy - tight / 2)))
        clean = pixels[sy:sy + tight, sx:sx + tight].copy()
        boxed = clean.copy()
        cv2.rectangle(boxed, (round(box[0] - sx), round(box[1] - sy)),
            (round(box[0] + w - sx), round(box[1] + h - sy)), (255, 0, 255), 1)
        tile = np.full((285, 480, 3), 20, np.uint8)
        tile[30:270, :240] = cv2.resize(clean, (240, 240), interpolation=cv2.INTER_NEAREST)
        tile[30:270, 240:] = cv2.resize(boxed, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"review{iid} discovery{discovery_id} {context}", (3, 20), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
        tiles.append(tile)
    base = OUT / "annotations.coco.json"
    _write_json_atomic(base, {"info": {"annotation_task": "ball", "annotation_status": "unreviewed",
        "source_layout": "per_image", "intended_split": "train", "training_admitted": False,
        "description": "Explicit assistant visual ball selections from downloaded training games. New source frames of known events, not independent match moments."},
        "images": images, "annotations": [], "categories": [{"id": 1, "name": "ball"}], "licenses": []})
    _write_json_atomic(OUT / "review-drafts.json", {"schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(base), "author": "assistant_explicit_native_visual_selection",
        "human_approved": False, "method": "Individual clean-pixel and temporal inspection, not automatic model confidence admission.", "drafts": drafts})
    for start in range(0, len(tiles), 8):
        page = tiles[start:start + 8]
        page += [np.zeros_like(tiles[0])] * (8 - len(page))
        cv2.imwrite(str(OUT / "geometry" / f"page-{start // 8 + 1:02d}.png"), np.vstack([np.hstack(page[j:j + 2]) for j in range(0, 8, 2)]))
    _write_json_atomic(OUT / "selection-evidence.json", {"selections": selected, "training_admitted": False,
        "discovery_sha256": sha256_file(DISC / "discovery.json"), "geometry_check_pending": True,
        "rejected_or_uncertain_discovery_ids": sorted(set(rows) - set(choices)),
        "counts": {"selected_frames": len(selected), "visible_partial": len(FEET) + len(BODY) + len(KEEPER) + len(HANDS),
            "context": dict(Counter(s["ball_context"] for s in selected)),
            "source": dict(Counter(s["source_name"] for s in selected)),
            "known_event_groups": len({s["event_id"] for s in selected})},
        "limits": "No training admission yet. Unknown or rejected observations are not negative labels. Existing human labels and frozen validation/test remain unchanged."})
    session = BallAnnotationReviewStore(OUT).session_payload()
    print(session["progress"], flush=True)
    print(read_json(OUT / "selection-evidence.json")["counts"], flush=True)


if __name__ == "__main__":
    main()
