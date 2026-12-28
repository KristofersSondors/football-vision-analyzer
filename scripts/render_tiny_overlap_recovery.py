"""Two full30s source comparisons of the small, unpromoted motion-recovery gain."""

import colorsys
import json
import shutil
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import benchmark_learned_player_reacquisition as experiment
import cv2
import numpy as np
from benchmark_player_lookahead import read_rows

from football_vision.pipeline import sha256_file


def text(image, value, location, *, colour=(235, 235, 235), size=0.62):
    cv2.putText(image, value, location, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def panel(image, rows):
    scale = 1280 / image.shape[1]
    height = round(image.shape[0] * scale)
    top = (636 - height) // 2
    result = np.full((636, 1280, 3), 12, np.uint8)
    result[top : top + height] = cv2.resize(image, (1280, height), interpolation=cv2.INTER_AREA)
    for row in rows:
        if row.track_id is None or row.label != "player" or not row.field_filter_accepted:
            continue
        colour = tuple(
            round(c * 255)
            for c in reversed(colorsys.hsv_to_rgb((row.track_id * 0.61803398875) % 1, 0.65, 1))
        )
        a = (round(row.bbox.x1 * scale), top + round(row.bbox.y1 * scale))
        b = (round(row.bbox.x2 * scale), top + round(row.bbox.y2 * scale))
        cv2.rectangle(result, a, b, colour, 1, cv2.LINE_AA)
        cv2.putText(
            result,
            str(row.track_id),
            (a[0], max(12, a[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            result,
            str(row.track_id),
            (a[0], max(12, a[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            colour,
            1,
            cv2.LINE_AA,
        )
    return result


def main():
    plan = experiment.checked_plan()
    target = experiment.OUT / "preview"
    target.mkdir(exist_ok=False)
    report = json.loads((experiment.OUT / "screen/comparison.json").read_text())
    baseline = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Local FFmpeg required for browser-compatible preview")
    cv2.setNumThreads(2)
    intermediate = target / "source-comparison.mp4"
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2560, 820))
    if not writer.isOpened():
        raise ValueError("Cannot open comparison writer")
    checks, frame_count = 0, 0
    try:
        for name, spec in plan["sources"].items():
            source = read_rows(Path(plan["inputs"][name]["forward"]["path"]))
            recovered = read_rows(experiment.OUT / "screen" / name / "motion-only-1.0.jsonl")
            grouped = [defaultdict(list), defaultdict(list)]
            for before, after in zip(source, recovered, strict=True):
                if (
                    replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id)
                    != before
                ):
                    raise ValueError("Preview source measurement changed")
                grouped[0][before.frame_index].append(before)
                grouped[1][after.frame_index].append(after)
                checks += 1
            capture = cv2.VideoCapture(spec["video"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
            try:
                for frame in range(spec["start"], spec["stop"]):
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Comparison video source frame misalignment")
                    canvas = np.full((820, 2560, 3), (24, 23, 16), np.uint8)
                    text(
                        canvas,
                        "FOOTBALL VISION / OFFLINE GAP RECOVERY / EXPERIMENTAL, NOT PROMOTED",
                        (24, 30),
                    )
                    text(
                        canvas,
                        f"{name}: complete 30s development block | no gap positions invented",
                        (24, 62),
                        colour=(102, 215, 245),
                    )
                    metrics = [
                        baseline["clips"][name]["0"],
                        report["clips"][name]["motion-only-1.0"],
                    ]
                    for column in range(2):
                        metric = metrics[column]
                        text(
                            canvas,
                            "CURRENT: causal ByteTrack"
                            if column == 0
                            else "EXPERIMENT: measured-only 1s motion gap recovery",
                            (column * 1280 + 24, 99),
                        )
                        text(
                            canvas,
                            f"Full block IDF1 {metric['IDF1'] * 100:.2f}% | HOTA {metric['HOTA'] * 100:.2f}% | switches {metric['IDSW']}",
                            (column * 1280 + 24, 130),
                        )
                        canvas[150:786, column * 1280 : (column + 1) * 1280] = panel(
                            image, grouped[column][frame]
                        )
                    text(
                        canvas,
                        f"Source {frame / 25:.2f}s | actual observed boxes | colours are track IDs, not teams | trained appearance did not cause this gain",
                        (24, 809),
                        size=0.57,
                    )
                    writer.write(canvas)
                    frame_count += 1
                    if frame == spec["start"] + 375:
                        cv2.imwrite(str(target / (name + ".jpg")), canvas)
            finally:
                capture.release()
    finally:
        writer.release()
    output = target / "player-gap-recovery-comparison.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(intermediate),
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    capture = cv2.VideoCapture(str(output))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    if decoded != frame_count or frame_count != 1500:
        raise ValueError("Final preview frame count differs from both complete30s blocks")
    probe = shutil.which("ffprobe")
    metadata = (
        json.loads(
            subprocess.check_output(
                [
                    probe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,pix_fmt,width,height,avg_frame_rate,duration",
                    "-of",
                    "json",
                    str(output),
                ],
                text=True,
            )
        )
        if probe
        else None
    )
    if metadata and metadata["streams"][0]["codec_name"] != "h264":
        raise ValueError("Expected browser-compatible H.264 preview")
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "output": str(output),
                "sha256": sha256_file(output),
                "frames": frame_count,
                "duration_seconds": 60,
                "measurement_pairs_verified": checks,
                "video_metadata": metadata,
                "scope": "Both complete exposed30s blocks, not new-time or unseen-game evidence. Offline motion-only control, not a promoted/neural improvement. New visual training results are separate and did not reduce aggregate switches. No GT overlays or synthetic positions.",
            },
            indent=2,
        )
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
