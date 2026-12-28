"""Observed-only side-by-side proof, including the regressing development clip."""

import json
import shutil
import subprocess

import cv2
import numpy as np
from benchmark_player_motion_candidates import BASE, VIDEO
from render_player_reid_comparison import draw, records, text

from football_vision.pipeline import sha256_file


def main():
    out = BASE / "motion-candidate-preview-v1"
    out.mkdir(exist_ok=False)
    dev = BASE / "motion-candidates-v3"
    fresh = BASE / "motion-fresh-window-v1"
    report = json.loads((dev / "comparison.json").read_text())
    new = json.loads((fresh / "comparison.json").read_text())
    segments = [
        ("first", 0, dev / "first", "DEVELOPMENT"),
        ("later", 4500, dev / "later", "DEVELOPMENT / small HOTA regression"),
        ("exposed-5250", 5250, dev / "exposed-5250", "REUSED DEVELOPMENT"),
        ("exposed-5750", 5750, dev / "exposed-5750", "REUSED DEVELOPMENT"),
        ("fresh", 2250, fresh, "NEW TIME WINDOW / same training match"),
    ]
    frames_written = 0
    source = out / "comparison-source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2560, 820))
    cap = cv2.VideoCapture(str(VIDEO))
    if not writer.isOpened() or not cap.isOpened():
        raise RuntimeError("Cannot open comparison encoder or source")
    metrics = {}
    try:
        for name, start, folder, label in segments:
            before = records(folder / "baseline/detections.jsonl")
            after = records(folder / "cbiou-small/detections.jsonl")
            values = new if name == "fresh" else report["clips"][name]["arms"]
            b, c = values["baseline"], values["cbiou-small"]
            metrics[name] = {"baseline": b, "cbiou-small": c}
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for frame in range(start, start + 250):
                ok, image = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Missing or misaligned source frame")
                canvas = np.full((820, 2560, 3), (24, 18, 13), dtype=np.uint8)
                canvas[110:746, :1280] = draw(image, before[frame])
                canvas[110:746, 1280:] = draw(image, after[frame])
                for offset, title, m in [
                    (0, "BYTETRACK CONTROL", b),
                    (1280, "C-BIoU / EXPERIMENTAL", c),
                ]:
                    text(canvas, title, (20 + offset, 30), 0.7)
                    text(
                        canvas,
                        f"IDF1 {100 * m['IDF1']:.2f}% | HOTA {100 * m['HOTA']:.2f}% | "
                        f"ID switches {m['IDSW']}",
                        (20 + offset, 62),
                        0.57,
                    )
                    text(canvas, f"{label} / f{frame}", (20 + offset, 91), 0.52)
                text(
                    canvas,
                    "Real detector observations only | colours/IDs are tracks, NOT names or teams",
                    (20, 774),
                    0.6,
                )
                text(
                    canvas,
                    "One exposed SoccerTrack training match | candidate NOT promoted universally | no ball-model changes",
                    (20, 803),
                    0.58,
                )
                writer.write(canvas)
                frames_written += 1
                if frame == start:
                    cv2.imwrite(str(out / f"frame-{start}.jpg"), canvas)
            print(f"Rendered {name}: {frames_written}/1250 frames", flush=True)
    finally:
        cap.release()
        writer.release()
    target = out / "player-cbiou-comparison.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("H.264 ffmpeg encoder is required for browser playback")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    inspect = cv2.VideoCapture(str(target))
    try:
        if (
            round(inspect.get(cv2.CAP_PROP_FRAME_COUNT)) != 1250
            or inspect.get(cv2.CAP_PROP_FPS) != 25
        ):
            raise ValueError("Export duration or timing changed")
        for index in [0, 250, 500, 750, 1000, 1249]:
            inspect.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = inspect.read()
            if not ok or image.shape[:2] != (820, 2560):
                raise ValueError("Export spot-decode failed")
    finally:
        inspect.release()
    totals = {
        arm: {
            "mean_IDF1": float(np.mean([v[arm]["IDF1"] for v in metrics.values()])),
            "mean_HOTA": float(np.mean([v[arm]["HOTA"] for v in metrics.values()])),
            "IDSW": sum(v[arm]["IDSW"] for v in metrics.values()),
            "CLR_TP": sum(v[arm]["CLR_TP"] for v in metrics.values()),
            "CLR_FP": sum(v[arm]["CLR_FP"] for v in metrics.values()),
        }
        for arm in ["baseline", "cbiou-small"]
    }
    (out / "evidence.json").write_text(
        json.dumps(
            {
                "video_sha256": sha256_file(target),
                "frames": frames_written,
                "fps": 25,
                "duration_seconds": 50,
                "totals": totals,
                "clips": metrics,
                "limits": "Macro-average over five same-match excerpts, not a joined-sequence global IDF1. "
                "Unmatched people include unlabelled officials. Repeated development; not final test.",
                "default_changed": False,
                "ball_model_changed": False,
            },
            indent=2,
        )
    )
    print(json.dumps({"video": str(target), "totals": totals}, indent=2), flush=True)


if __name__ == "__main__":
    main()
