"""A separate, revisioned review desk for human-directed ball tracking."""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.context.camera_motion import SceneCutDetector
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.pipeline import _render_final_video, sha256_file
from football_vision.tracking.active_ball import ActiveBallTracker, validate_event
from football_vision.training.review import _write_json_atomic


class StaleRevision(ValueError):
    pass


class ActiveBallReviewStore:
    def __init__(self, job: Path, directory: Path, config_path: Path):
        self.job, self.directory = job.resolve(), directory.resolve()
        self.manifest_path = self.job / "manifest.json"
        self.records_path = self.job / "detections.jsonl"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest["status"] != "succeeded":
            raise ValueError("Choose a completed tracking job")
        if self.manifest.get("kind") == "guided-ball-replay" or self.manifest["configuration"].get("ball_controls"):
            raise ValueError("Open the original model job, not a human-guided replay")
        self.source = Path(self.manifest["source_video"])
        self.metadata = probe_video(self.source)
        if sha256_file(self.source) != self.manifest["source_sha256"]:
            raise ValueError("Video no longer matches this tracking job")
        self.count = self.manifest.get("counters", {}).get("processed_frames",
                                                                       self.manifest.get("processed_frames"))
        if type(self.count) is not int or not 1 <= self.count <= 18000:
            raise ValueError("Use a completed review clip of at most 18,000 analyzed frames")
        self.config = load_config(config_path)
        self.stride = self.config.processing.every_n_frames
        if self.stride != self.manifest["configuration"]["processing"]["every_n_frames"]:
            raise ValueError("Review sampling must match the tracking job")
        if not self.config.ball_tracking.enabled:
            raise ValueError("This desk requires ball tracking")
        self.config = replace(self.config, processing=replace(self.config.processing, max_frames=self.count))
        self.records = [Detection.from_dict(json.loads(line))
                        for line in self.records_path.read_text(encoding="utf-8").splitlines()]
        self.by_frame = defaultdict(list)
        for item in self.records:
            if item.detection_id.startswith(("manual-active-", "assistant-active-")):
                raise ValueError("Use original observations, not manual anchors")
            if item.frame_index % self.stride or not 0 <= item.frame_index < self.count * self.stride:
                raise ValueError("Records lie outside the review interval")
            self.by_frame[item.frame_index].append(item)
        self.candidates = defaultdict(list)
        for item in self.records:
            if item.label == "ball":
                self.candidates[item.frame_index].append(item)
        extra = self.job / "crop-candidates.jsonl"
        if extra.is_file():
            for line in extra.read_text(encoding="utf-8").splitlines():
                for value in json.loads(line)["candidates"]:
                    item = Detection.from_dict(value)
                    if item.frame_index in range(0, self.count * self.stride, self.stride):
                        existing = self.candidates[item.frame_index]
                        if not any(other.detection_id == item.detection_id for other in existing):
                            existing.append(item)
        self.cuts = set(self.manifest.get("scene_cut_frames", []))
        cut_detector = SceneCutDetector(self.config.global_analysis.scene_cut_threshold)
        decoded = 0
        for packet in iter_video_frames(self.source, every_n_frames=self.stride, max_frames=self.count):
            decoded += 1
            if cut_detector.update(packet.image):
                self.cuts.add(packet.frame_index)
        if decoded != self.count:
            raise ValueError("Source no longer decodes to the completed job's frame count")
        self.input_hashes = {str(path): sha256_file(path) for path in
                             (self.manifest_path, self.records_path, *([extra] if extra.exists() else []))}
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "active-ball-controls.json"
        self.lock = threading.RLock()
        self.queue = self._build_queue()
        with self.transaction():
            self._state()

    @contextmanager
    def transaction(self):
        with self.lock, (self.directory / ".control.lock").open("a+b") as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                if any(sha256_file(Path(path)) != digest for path, digest in self.input_hashes.items()):
                    raise ValueError("Tracking inputs changed; restart this review session")
                yield
            finally:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _state(self):
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if (state.get("kind") != "active-ball-controls" or state.get("schema_version") != "1.0"
                    or state.get("source_sha256") != self.manifest["source_sha256"]
                    or state.get("records_sha256") != self.input_hashes[str(self.records_path)]):
                raise ValueError("This control folder belongs to another tracking job")
            if (type(state.get("revision")) is not int or state["revision"] < 0
                    or not isinstance(state.get("events"), dict)):
                raise ValueError("Invalid saved controls")
            for key, event in state["events"].items():
                index = int(key)
                if str(index) != key or index % self.stride or not 0 <= index < self.count * self.stride:
                    raise ValueError("Saved control frame is outside this clip")
                validate_event(event, width=self.metadata.width, height=self.metadata.height)
            return state
        return {"schema_version": "1.0", "kind": "active-ball-controls", "revision": 0,
                "source_sha256": self.manifest["source_sha256"],
                "records_sha256": self.input_hashes[str(self.records_path)],
                "width": self.metadata.width, "height": self.metadata.height,
                "source_video": str(self.source), "events": {}, "reviews": {}, "history": []}

    def _build_queue(self):
        queue, run_start, reason = [], None, None
        for index in range(0, (self.count + 1) * self.stride, self.stride):
            balls = [x for x in self.by_frame[index] if x.label == "ball"]
            current = ("Ball missing" if not balls else "Zoom recovery — verify"
                       if any(x.detection_id.startswith("recovery-") for x in balls) else None)
            if index == self.count * self.stride:
                current = None
            if current != reason:
                if reason is not None:
                    end = index - self.stride
                    queue.append({"id": f"{run_start}:{end}", "start": run_start, "end": end,
                                  "frame": run_start, "reason": reason})
                run_start, reason = index, current
        return queue

    def _preview(self, state):
        events = {int(index): value for index, value in state["events"].items()}
        tracker = ActiveBallTracker(self.config.ball_tracking, frame_width=self.metadata.width,
                                   frame_height=self.metadata.height, events=events, fps=self.metadata.fps)
        frames, guided = [], []
        for index in range(0, self.count * self.stride, self.stride):
            if index in self.cuts:
                tracker.reset()
            selected = tracker.update(self.candidates[index], timestamp_seconds=index / self.metadata.fps,
                                      participant_detections=[x for x in self.by_frame[index] if x.label != "ball"])
            guided.extend([x for x in self.by_frame[index] if x.label != "ball"] + selected)
            frames.append({"index": index, "status": tracker.status,
                           "candidates": [x.to_dict() for x in self.candidates[index]],
                           "guided": [x.to_dict() for x in selected]})
        return frames, guided

    def session_payload(self):
        with self.transaction():
            state = self._state()
            frames, _ = self._preview(state)
            return {"name": self.source.name, "fps": self.metadata.fps, "stride": self.stride,
                    "width": self.metadata.width, "height": self.metadata.height,
                    "count": self.count, "state": state, "queue": self._review_queue(state), "frames": frames,
                    "controls_path": str(self.state_path),
                    "preview_note": "Guided preview uses saved candidates. It does not run new detection or train the model."}

    def _review_queue(self, state):
        drafts = [{"id": f"assistant:{key}", "start": int(key), "end": int(key),
                   "frame": int(key), "reason": "AI draft selection — verify"}
                  for key, event in sorted(state["events"].items(), key=lambda pair: int(pair[0]))
                  if event.get("author") == "assistant" and event["action"] == "select"]
        return drafts + self.queue

    def save(self, payload):
        with self.transaction():
            state = self._state()
            if type(payload.get("revision")) is not int or payload["revision"] != state["revision"]:
                raise StaleRevision("Another tab saved changes. Reload before saving your selection.")
            if payload.get("type") == "event":
                index = payload.get("frame")
                if type(index) is not int or index % self.stride or not 0 <= index < self.count * self.stride:
                    raise ValueError("Invalid source frame")
                key = str(index)
                old = state["events"].get(key)
                if payload.get("action") == "remove":
                    state["events"].pop(key, None)
                else:
                    state["events"][key] = validate_event(payload, width=self.metadata.width,
                                                         height=self.metadata.height)
                change = {"frame": index, "before": old, "after": state["events"].get(key)}
            elif payload.get("type") == "review":
                key, decision = payload.get("id"), payload.get("decision")
                if key not in {x["id"] for x in self._review_queue(state)} or decision not in {"okay", "needs_label", "uncertain"}:
                    raise ValueError("Choose a valid review decision")
                change = {"queue_id": key, "before": state["reviews"].get(key), "after": decision}
                state["reviews"][key] = decision
            else:
                raise ValueError("Unknown control action")
            state["revision"] += 1
            state["history"].append({**change, "at": datetime.now(UTC).isoformat()})
            _write_json_atomic(self.state_path, state, backup=True)
        return self.session_payload()

    def frame_bytes(self, index):
        if type(index) is not int or index % self.stride or not 0 <= index < self.count * self.stride:
            raise ValueError("Frame is outside this clip")
        capture = cv2.VideoCapture(str(self.source))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Could not decode the requested frame")
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("Could not encode this frame")
            return encoded.tobytes()
        finally:
            capture.release()

    def export(self, revision):
        with self.transaction():
            state = self._state()
            if type(revision) is not int or state["revision"] != revision:
                raise StaleRevision("The controls changed. Reload before exporting.")
            if not any(x["action"] == "select" for x in state["events"].values()):
                raise ValueError("Select the active ball before exporting a guided result")
            _, records = self._preview(state)
            output = self.directory / "exports" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            output.mkdir(parents=True, exist_ok=False)
            _write_json_atomic(output / "active-ball-controls.json", state)
            manifest = {"status": "running", "kind": "guided-ball-replay",
                        "source_video": str(self.source), "source_sha256": state["source_sha256"],
                        "source_job": str(self.job), "source_records_sha256": state["records_sha256"],
                        "configuration": self.config.to_dict(), "control_revision": revision,
                        "controls_sha256": sha256_file(output / "active-ball-controls.json"),
                        "counters": {"processed_frames": self.count},
                        "limitations": "Guided replay of saved candidates. Assistant anchors are unverified AI drafts. Not new inference, training labels, or autonomous accuracy."}
            project = Path(__file__).resolve().parents[3]
            manifest["code_sha256"] = {str(p.relative_to(project)): sha256_file(p)
                                       for p in sorted((project / "src").rglob("*.py"))}
            manifest["counters"]["manual_ball_selections"] = sum(
                item.detection_id.startswith("manual-active-") for item in records)
            manifest["counters"]["assistant_ball_selections"] = sum(
                item.detection_id.startswith("assistant-active-") for item in records)
            manifest["scene_cut_frames"] = sorted(self.cuts)
            try:
                with (output / "detections.jsonl").open("w", encoding="utf-8") as handle:
                    for item in records:
                        handle.write(json.dumps(item.to_dict()) + "\n")
                _render_final_video(self.source, output / "detections.jsonl", output / "annotated.mp4",
                                    self.metadata, self.config, scene_cut_frames=self.cuts,
                                    expected_processed_frames=self.count)
                manifest["status"] = "succeeded"
            except Exception as exc:
                manifest.update(status="failed", error=str(exc))
                raise
            finally:
                _write_json_atomic(output / "manifest.json", manifest)
            return {"output": str(output), "message": "Guided result saved. Original tracking and labels are unchanged."}
