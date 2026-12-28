"""Inspect why actual native candidates fail the current per-frame pitch gate."""

import cv2
import numpy as np
from check_native_contact_video import ROOT, SOURCE
from check_partial_contact_with_people import PEOPLE, RecordedPeople

from football_vision.calibration import DynamicPitchRegionFilter, fit_pitch_color_profile
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.ingestion import probe_video
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT / "outputs/diagnostics/native-contact-field-20261027-v1"
INPUT = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1/candidates.json"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/ball-partial-offline-research-v1.json")
    metadata = probe_video(SOURCE)
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = DynamicPitchRegionFilter(config.field_filter, profile, width=metadata.width, height=metadata.height, fps=metadata.fps)
    candidates = {p["frame_index"]: p for p in read_json(INPUT)}
    capture = cv2.VideoCapture(str(SOURCE))
    index, report, panels = 0, [], []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index / metadata.fps
            participants = people.detect(frame, frame_index=index, timestamp_seconds=timestamp)
            row = candidates.get(index)
            native = []
            if row:
                x, y, w, h = row["bbox"]
                native = [Detection(f"candidate-{index}", index, timestamp, "ball", row["score"],
                    BoundingBox(x, y, x + w, y + h), role="ball")]
            accepted, rejected = pitch.partition(participants + native, frame=frame, timestamp_seconds=timestamp)
            if row:
                ball = next(d for d in accepted + rejected if d.detection_id == native[0].detection_id)
                diagnostic = pitch.diagnostics()["last_frame"]
                report.append({"frame_index": index, "bbox": row["bbox"], "score": row["score"],
                    "ball_status": ball.participant_status, "geometry": diagnostic,
                    "contact_people": [{"bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height], "status": d.participant_status}
                        for d in accepted + rejected if d.label != "ball"
                        and d.bbox.x1 <= x + w / 2 <= d.bbox.x2 and d.bbox.y1 <= y + h / 2 <= d.bbox.y2]})
                if ball.participant_status != "on_field":
                    preview = cv2.resize(frame, (640, 360))
                    cv2.circle(preview, (round((x + w / 2) / 3), round((y + h / 2) / 3)), 7, (255, 0, 255), 2)
                    a, b = diagnostic.get("near_touchline_slope"), diagnostic.get("near_touchline_intercept")
                    if a is not None:
                        # Geometry is measured at the configured analysis width.
                        sx = min(config.field_filter.analysis_width, metadata.width) / metadata.width
                        cv2.line(preview, (0, round(b / sx / 3)), (639, round((a * 1919 * sx + b) / sx / 3)), (0, 0, 255), 2)
                    tile = np.full((390, 640, 3), 20, np.uint8)
                    tile[30:] = preview
                    cv2.putText(tile, f"f{index} {ball.participant_status}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                    panels.append(tile)
            index += 1
    finally:
        capture.release()
    for start in range(0, len(panels), 4):
        selected = panels[start:start + 4]
        selected += [np.zeros_like(panels[0]) for _ in range(4 - len(selected))]
        cv2.imwrite(str(OUT / f"rejected-page-{start // 4 + 1}.png"), np.vstack([np.hstack(selected[:2]), np.hstack(selected[2:])]))
    _write_json_atomic(OUT / "report.json", {"source_sha256": sha256_file(SOURCE), "input_sha256": sha256_file(INPUT),
        "candidates": report, "production_changed": False, "training_started": False})
    print([(p["frame_index"], p["ball_status"], p["geometry"].get("geometry_source"))
        for p in report if p["ball_status"] != "on_field"], flush=True)


if __name__ == "__main__":
    main()
