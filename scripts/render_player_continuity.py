"""Render a fixed one-minute development comparison with aligned source coordinates."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from improve_player_continuity import OUT, plan
from render_player_lookahead import draw, grouped, text

from football_vision.pipeline import sha256_file


def main(arm):
    record = plan()
    verification = json.loads((OUT / "verification.json").read_text())
    selected = verification["arms"][arm]
    folder = OUT / "previews" / f"{arm}-v2"
    folder.mkdir(parents=True, exist_ok=False)
    raw = folder / "comparison-source.mp4"
    target = folder / "player-continuity-comparison.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2048, 820))
    if not writer.isOpened():
        raise ValueError("Cannot create comparison video")
    receipts = []
    try:
        for match in record["inputs"]:
            result = selected[match]
            candidate = OUT / result["prediction_file"]
            expected = result["prediction_sha256"]
            if sha256_file(candidate) != expected:
                raise ValueError("Preview candidate changed after scoring")
            before_path = OUT / "high-screen" / match / "high-default.jsonl"
            data = [grouped(before_path), grouped(candidate)]
            metrics = [record["inputs"][match]["controls"]["trained"], result["metrics"]]
            capture = cv2.VideoCapture(record["sources"][match]["video"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, 500)
            zoom_center = None
            try:
                for frame in range(500, 1250):
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Preview frame missing or misaligned")
                    width, height = image.shape[1], image.shape[0]
                    crop_width, crop_height = min(1920, width), min(720, height)
                    anchors = data[0][frame]
                    centre = (
                        np.median(
                            [
                                [
                                    (r["bbox"]["x1"] + r["bbox"]["x2"]) / 2,
                                    (r["bbox"]["y1"] + r["bbox"]["y2"]) / 2,
                                ]
                                for r in anchors
                            ],
                            axis=0,
                        )
                        if anchors
                        else np.array([width / 2, height / 2])
                    )
                    zoom_center = (
                        centre if zoom_center is None else 0.85 * zoom_center + 0.15 * centre
                    )
                    left = round(np.clip(zoom_center[0] - crop_width / 2, 0, width - crop_width))
                    top = round(np.clip(zoom_center[1] - crop_height / 2, 0, height - crop_height))
                    overview_width = min(1024, round(270 * width / height))
                    overview_height = round(overview_width * height / width)
                    canvas = np.full((820, 2048, 3), (24, 29, 24), np.uint8)
                    text(
                        canvas,
                        f"FOOTBALL VISION  /  CLIP {match}  /  FIXED DEVELOPMENT COMPARISON",
                        (20, 28),
                        size=0.62,
                    )
                    for col, title in enumerate(
                        ["TRAINED PRECISION CONTROL", "RECOVERY CANDIDATE"]
                    ):
                        offset = col * 1024
                        text(canvas, title, (offset + 20, 62), size=0.57)
                        m = metrics[col]
                        precision = m["CLR_TP"] / (m["CLR_TP"] + m["CLR_FP"])
                        text(
                            canvas,
                            f"Full 2-min score: switches {m['IDSW']} | matched {m['CLR_TP']} | precision {precision:.1%}",
                            (offset + 20, 89),
                            size=0.48,
                        )
                        overview_left = offset + (1024 - overview_width) // 2
                        canvas[
                            110 : 110 + overview_height,
                            overview_left : overview_left + overview_width,
                        ] = draw(
                            image, data[col][frame], width=overview_width, height=overview_height
                        )
                        canvas[400:784, offset : offset + 1024] = draw(
                            image,
                            data[col][frame],
                            width=1024,
                            height=384,
                            left=left,
                            top=top,
                            crop_width=crop_width,
                            crop_height=crop_height,
                        )
                    text(
                        canvas, "Shared zoom follows measured baseline players", (20, 396), size=0.4
                    )
                    text(
                        canvas,
                        f"Source {frame / 25:.2f}s | actual observations only | colours are track IDs, not teams | {'offline future frames' if result['offline_future_observations'] else 'causal online IDs'} | not final validation",
                        (20, 808),
                        size=0.49,
                    )
                    writer.write(canvas)
                    if frame == 875 and not cv2.imwrite(
                        str(folder / f"{match}-frame-875.jpg"), canvas
                    ):
                        raise ValueError("Preview inspection image not saved")
            finally:
                capture.release()
            receipts.append({"match": match, "frames": [500, 1250], "candidate_sha256": expected})
    finally:
        writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Local FFmpeg required for browser-compatible playback")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(raw),
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    capture = cv2.VideoCapture(str(target))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    if count != 1500:
        raise ValueError("Comparison video does not decode completely")
    (folder / "receipt.json").write_text(
        json.dumps(
            {
                "segments": receipts,
                "decoded_frames": count,
                "video_sha256": sha256_file(target),
                "arm": arm,
                "passes_development_gates": arm in verification["eligible_on_both"],
                "renderer_sha256": sha256_file(Path(__file__)),
            },
            indent=2,
        )
    )
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    main(parser.parse_args().arm)
