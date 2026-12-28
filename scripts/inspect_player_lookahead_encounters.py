"""Explain the previous day regression; no annotations enter any runtime resolver."""

import json

import cv2
import numpy as np
from benchmark_long_player_lookahead import OUT as LONG
from benchmark_long_player_lookahead import ROOT
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_verified_player_lookahead import OUT

from football_vision.evaluation.player_identity import evaluate_identities


def main():
    folder = OUT / "prior-day-inspection"
    folder.mkdir(exist_ok=False)
    name = "day-3250-3999"
    spec = json.loads((LONG / "locked-plan.json").read_text())["sources"][name]
    before = read_rows(LONG / "inputs" / name / "forward.jsonl")
    after = read_rows(LONG / "adaptive/screen" / name / "detections.jsonl")
    originals = {d.detection_id: d for d in before}
    events = [
        e
        for e in json.loads((LONG / "adaptive/screen" / name / "audit.json").read_text())["events"]
        if e["accepted"]
    ]
    capture = cv2.VideoCapture(spec["video"])
    receipts = []
    try:
        for event in events:
            start, end = event["start_frame"], event["decision_frame"]
            changed = [
                d
                for d in after
                if start <= d.frame_index <= end
                and d.track_id != originals[d.detection_id].track_id
            ]
            focus = set(event["source_ids"] + event["outgoing_source_ids"])
            frames = [start - 12, start, (start + end) // 2, end - 12, end]
            relevant = [d for d in before if d.frame_index in frames and d.track_id in focus]
            x1 = max(0, int(min(d.bbox.x1 for d in relevant)) - 50)
            y1 = max(0, int(min(d.bbox.y1 for d in relevant)) - 45)
            x2 = min(4096, int(max(d.bbox.x2 for d in relevant)) + 50)
            y2 = min(1080, int(max(d.bbox.y2 for d in relevant)) + 45)
            crop_width, crop_height = x2 - x1, y2 - y1
            panel_height = max(150, round(crop_height * 440 / crop_width))
            atlas = np.full((2 * (panel_height + 45), 5 * 440, 3), 20, np.uint8)
            for col, frame in enumerate(frames):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Inspection frame misaligned")
                for row, data in enumerate([before, after]):
                    top, left = row * (panel_height + 45), col * 440
                    panel = cv2.resize(image[y1:y2, x1:x2], (440, panel_height))
                    for d in data:
                        if (
                            d.frame_index != frame
                            or originals[d.detection_id].track_id not in focus
                        ):
                            continue
                        box = d.bbox
                        a = (
                            round((box.x1 - x1) * 440 / crop_width),
                            round((box.y1 - y1) * panel_height / crop_height),
                        )
                        b = (
                            round((box.x2 - x1) * 440 / crop_width),
                            round((box.y2 - y1) * panel_height / crop_height),
                        )
                        colour = (230, 200, 40) if d.track_id == min(focus) else (70, 140, 255)
                        cv2.rectangle(panel, a, b, colour, 1)
                        cv2.putText(
                            panel,
                            str(d.track_id),
                            (a[0], max(15, a[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            colour,
                            1,
                            cv2.LINE_AA,
                        )
                    atlas[top + 40 : top + 40 + panel_height, left : left + 440] = panel
                    caption = f"{'Causal' if row == 0 else 'Old adaptive'} frame {frame}"
                    cv2.putText(
                        atlas,
                        caption,
                        (left + 6, top + 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )
            if not cv2.imwrite(str(folder / f"event-{start}.jpg"), atlas):
                raise ValueError("Failed to save native-source inspection")
            evaluation_frames = list(range(spec["start"], end + 1))
            truth = truth_for(spec["labels"], evaluation_frames)
            metrics = {
                arm: evaluate_identities(
                    data,
                    truth,
                    evaluation_frames,
                    trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                )
                for arm, data in [("causal", before), ("adaptive", after)]
            }
            receipts.append(
                {
                    "event": event,
                    "changed_observation_count": len(changed),
                    "changed_frames": sorted({d.frame_index for d in changed}),
                    "prefix_metrics": metrics,
                    "note": "Cumulative prefix diagnosis, not independent per-event causal attribution",
                }
            )
    finally:
        capture.release()
    (folder / "diagnosis.json").write_text(json.dumps(receipts, indent=2))
    print(
        [
            (
                r["event"]["start_frame"],
                r["changed_observation_count"],
                {a: m["IDSW"] for a, m in r["prefix_metrics"].items()},
            )
            for r in receipts
        ]
    )


if __name__ == "__main__":
    main()
