"""Local-only player/radar inspection. No training or source-label writes."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from football_vision.calibration.pitch_map import fit_pitch_map, project_record

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8840)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    job = args.job.resolve()
    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
    source = Path(manifest["video"]["path"])
    if not source.is_file():
        raise FileNotFoundError(source)
    records = {}
    for line in (job / "detections.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records.setdefault(record["frame_index"], []).append(record)
    frames = sorted(records)
    video = cv2.VideoCapture(str(source))
    lock = threading.Lock()
    calibration = {}
    camera_maps = {}
    excluded_tracks = set()
    if args.calibration:
        saved = json.loads(args.calibration.read_text())
        if saved["job"] != job.name or saved["source_sha256"] != manifest["source_sha256"]:
            raise ValueError("Camera mapping belongs to a different source/job")
        camera_maps = {int(k): np.asarray(v) for k, v in saved["maps"].items()}
        excluded_tracks = set(saved["landmarks"].get("excluded_track_ids", []))

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200, content_type="application/json"):
            payload = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            request = urlparse(self.path)
            if request.path == "/":
                self.reply(
                    (ROOT / "frontend/pitch-replay/index.html").read_bytes(),
                    content_type="text/html; charset=utf-8",
                )
                return
            if request.path == "/meta":
                self.reply(
                    {
                        "video": manifest["video"],
                        "frames": frames,
                        "initial_frame": min(camera_maps) if camera_maps else frames[0],
                        "job": job.name,
                        "teams": sorted(
                            {
                                r.get("team_label", "unknown")
                                for batch in records.values()
                                for r in batch
                                if r.get("label") != "ball"
                            }
                        ),
                    }
                )
                return
            try:
                frame = int(parse_qs(request.query).get("frame", [frames[0]])[0])
                if frame not in records:
                    raise ValueError("Frame not in processed output")
                if request.path == "/frame":
                    with lock:
                        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        ok, image = video.read()
                    if not ok:
                        raise ValueError("Could not read video frame")
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise ValueError("Could not encode frame")
                    self.reply(encoded.tobytes(), content_type="image/jpeg")
                elif request.path == "/positions":
                    with lock:
                        current = dict(calibration)
                    valid = bool(current) and current["start"] <= frame <= current["end"]
                    matrix = current["matrix"] if valid else camera_maps.get(frame)
                    valid = matrix is not None
                    points = (
                        [
                            p
                            for r in records[frame]
                            if r.get("track_id") not in excluded_tracks
                            and (p := project_record(r, matrix))
                        ]
                        if valid
                        else []
                    )
                    self.reply({"calibrated": valid, "points": points, "records": records[frame]})
                else:
                    self.reply({"error": "Not found"}, 404)
            except (ValueError, KeyError) as exc:
                self.reply({"error": str(exc)}, 400)

        def do_POST(self):
            if self.path != "/calibrate":
                self.reply({"error": "Not found"}, 404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 10000:
                    raise ValueError("Invalid calibration size")
                data = json.loads(self.rfile.read(size))
                start, end = int(data["start"]), int(data["end"])
                if start not in records or end not in records or not start <= end:
                    raise ValueError("Use valid processed segment endpoints")
                matrix = fit_pitch_map(data["image"], data["pitch"])
                with lock:
                    calibration.update(matrix=matrix, start=start, end=end)
                self.reply({"ok": True, "start": start, "end": end})
            except (ValueError, KeyError, TypeError, cv2.error) as exc:
                self.reply({"error": str(exc)}, 400)

    print(f"Pitch replay: http://127.0.0.1:{args.port}/", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    finally:
        video.release()


if __name__ == "__main__":
    main()
