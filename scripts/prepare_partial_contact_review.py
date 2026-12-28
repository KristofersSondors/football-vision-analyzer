"""Stage temporally adjacent, provisional ball boxes for human partial-visibility review.

Source labels are anchors, not proof that neighboring frames remain partly visible.
This tool never admits the resulting batch to training.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("data/local/amateur-game.mp4")
SELECTION = ROOT / "outputs/partial-ball-amateur-104-20260929/selection.json"
DEST = ROOT / "data/annotations/partial-contact-review-160-20260929"
AUDIT = ROOT / "outputs/partial-contact-review-160-20260929"
SEEDS = (4, 7, 11, 16, 20, 22, 23, 24, 33, 38, 39, 40, 42, 43, 50, 53,
         59, 60, 64, 66, 67, 74, 77, 80, 84, 89, 94, 96, 98, 101, 102, 103)
OFFSETS = (-2, -1, 0, 1, 2)


def match_box(anchor: np.ndarray, frame: np.ndarray, box: list[float]) -> tuple[list[float], float]:
    x, y, w, h = box
    x, y, w, h = round(x), round(y), max(5, round(w)), max(5, round(h))
    # Match ball and immediate context, which is more stable than tiny ball pixels alone.
    pad = max(4, round(min(w, h) * .3))
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(anchor.shape[1], x+w+pad), min(anchor.shape[0], y+h+pad)
    template = cv2.cvtColor(anchor[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    radius = max(35, 3*max(w, h))
    sx0, sy0 = max(0, x0-radius), max(0, y0-radius)
    sx1, sy1 = min(frame.shape[1], x1+radius), min(frame.shape[0], y1+radius)
    search = cv2.cvtColor(frame[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
    corr = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(corr)
    dx, dy = sx0+loc[0]-x0, sy0+loc[1]-y0
    return [float(x+dx), float(y+dy), float(w), float(h)], float(score)


def main() -> None:
    if DEST.exists() or AUDIT.exists():
        raise ValueError("Refusing to overwrite a review or audit")
    (DEST / "images").mkdir(parents=True)
    AUDIT.mkdir(parents=True)
    records = {int(r["number"]): r for r in json.loads(SELECTION.read_text(encoding="utf-8"))}
    cap = cv2.VideoCapture(str(SOURCE))
    assert cap.isOpened(), SOURCE
    fps = cap.get(cv2.CAP_PROP_FPS)
    images, drafts, manifest, tiles = [], {}, [], []
    for seed in SEEDS:
        record = records[seed]
        center = int(record["source_frame_index"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, center)
        ok, anchor = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode anchor {center}")
        for offset in OFFSETS:
            frame_index = center+offset
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_index}")
            box, score = (list(map(float, record["bbox"])), 1.0) if offset == 0 else match_box(anchor, frame, record["bbox"])
            image_id = len(images)+1
            name = f"f{frame_index}.jpg"
            assert cv2.imwrite(str(DEST / "images" / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            images.append(dict(id=image_id, file_name=name, width=frame.shape[1], height=frame.shape[0],
                               source_frame_index=frame_index, source_timestamp_seconds=frame_index/fps,
                               parent_source_frame_index=frame_index, parent_source_timestamp_seconds=frame_index/fps,
                               ball_visibility="unreviewed"))
            # Deliberately leave the partial/clear/hidden decision open. The source pool had
            # semantic visibility errors, and a temporal neighbor is not safely auto-classified.
            drafts[str(image_id)] = dict(visibility="visible_unspecified", bbox=box,
                                         source_annotation_id=None,
                                         reason="Ball proposal propagated from a nearby reviewed anchor. Verify identity, box, and whether some of the ball is actually hidden.")
            manifest.append(dict(image_id=image_id, source_frame_index=frame_index,
                                 source_seed_number=seed, offset=offset, template_score=score, bbox=box))
            x, y, w, h = map(int, map(round, box))
            cx, cy = x+w//2, y+h//2
            left = max(0, min(frame.shape[1]-100, cx-50))
            top = max(0, min(frame.shape[0]-100, cy-50))
            crop = frame[top:top+100, left:left+100]
            tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(tile, (round((x-left)*2.4), round((y-top)*2.4)),
                          (round((x+w-left)*2.4), round((y+h-top)*2.4)), (255, 0, 255), 2)
            cv2.putText(tile, f"{image_id:03d} s{seed} {offset:+d} {score:.2f}", (4, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
            tiles.append(tile)
    cap.release()
    _write_json_atomic(DEST / "annotations.coco.json", dict(
        info=dict(annotation_task="ball", annotation_status="unreviewed", source_video=str(SOURCE),
                  source_sha256=sha256_file(SOURCE), parent_source_sha256=sha256_file(SOURCE),
                  source_match_id="afa-olaine-v-fs-metta", training_admitted=False,
                  intended_split="train", sampling_policy="32 contact anchors x five neighboring frames; proposals only"),
        images=images, annotations=[], categories=[dict(id=1, name="ball")], licenses=[]))
    _write_json_atomic(DEST / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(DEST / "annotations.coco.json"),
        author="automatic_anchor_propagation_not_visual_truth", human_approved=False,
        method="Reviewed-anchor boxes on center frames; local template matching on neighbors. Visibility deliberately unspecified. Correct wrong ball, box, or category before approval.",
        drafts=drafts))
    _write_json_atomic(AUDIT / "manifest.json", manifest)
    for offset in range(0, len(tiles), 20):
        page = tiles[offset:offset+20]
        sheet = np.vstack([np.hstack(page[row:row+5]) for row in range(0, 20, 5)])
        assert cv2.imwrite(str(AUDIT / f"contact-{offset//20+1:02d}.jpg"), sheet)
    progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
    assert progress["total"] == 160 and progress["reviewed"] == 0
    print(json.dumps(dict(progress=progress, audit=str(AUDIT), review=str(DEST))))


if __name__ == "__main__":
    main()
