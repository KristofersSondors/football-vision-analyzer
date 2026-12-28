"""Replay actual ball observations with recorded person boxes to exercise contact gates."""

import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.pipeline import run_analysis
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/experiments/partial-contact-runtime-20261026-v1"
OUT = ROOT / "outputs/experiments/partial-contact-people-replay-20261026-v1"
PEOPLE = ROOT / "outputs/validation-jobs-v3/20260904T161447Z-d72fc99b7b"


class RecordedPeople:
    name = "recorded-actual-person-observations-no-new-person-inference"

    def __init__(self, path):
        self.frames = defaultdict(list)
        for ordinal, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line)
            if row["label"] == "ball" or row["confidence"] < .35:
                continue
            b = row["bbox"]
            self.frames[row["frame_index"]].append(Detection(f"person-cache-{ordinal}", row["frame_index"],
                row["timestamp_seconds"], "player", row["confidence"], BoundingBox(b["x1"], b["y1"], b["x2"], b["y2"]),
                role="player", source_class_id=1))

    def detect(self, frame, *, frame_index, timestamp_seconds):
        return list(self.frames[frame_index])


class RecordedBall:
    name = "replay-actual-verified-partial-contact-ball-observations"

    def __init__(self, job):
        manifest = read_json(job / "manifest.json")
        raw = job / "raw-detections.jsonl"
        if sha256_file(raw) != manifest["summaries"]["raw_detections_sha256"]:
            raise ValueError("Actual ball observation cache changed")
        self.frames = {}
        for line in raw.read_text().splitlines():
            batch = json.loads(line)
            rows = []
            for row in batch["detections"]:
                if row["label"] == "ball":
                    detection = Detection.from_dict(row)
                    rows.append(replace(detection, detection_id=detection.detection_id.removeprefix("ball:")))
            self.frames[batch["frame_index"]] = rows
        if set(self.frames) != set(range(700)):
            raise ValueError("Ball observation cache is incomplete")
        self.last_recovered_detection_ids = set()
        self.statistics = {"frames": 700, "recovered_frames": manifest["summaries"]["corroborated_detail"]["recovered_frames"]}

    def detect(self, frame, *, frame_index, timestamp_seconds):
        rows = self.frames[frame_index]
        self.last_recovered_detection_ids = {d.detection_id for d in rows
            if "corroborated-detail" in d.detection_id or "partial-contact" in d.detection_id}
        return list(rows)


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    _write_json_atomic(OUT / "status.json", {"status": "waiting", "stage": "wait_for_actual_ball_video"})
    deadline = time.monotonic() + 3600
    while read_json(SOURCE / "status.json")["status"] != "completed":
        state = read_json(SOURCE / "status.json")
        if state["status"] == "failed" or time.monotonic() > deadline:
            raise RuntimeError("Actual ball-video experiment did not complete")
        time.sleep(15)
    if sha256_file(PEOPLE / "manifest.json") != "89a01b7dc15e20c98f44c5e73496027e580064ba6e585b6507f4ca0ca3283ab2":
        raise ValueError("Recorded person manifest changed")
    if sha256_file(PEOPLE / "detections.jsonl") != "00f5a14fabc7b6f9a5e99823bbca7b802d109c0b75b2a808b2273b99782659c9":
        raise ValueError("Recorded person observations changed")
    source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    if sha256_file(source) != read_json(PEOPLE / "manifest.json")["source_sha256"]:
        raise ValueError("People and ball observations use different videos")
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    original = read_json(SOURCE / "video-report.json")
    config = load_config(ROOT / "configs/ball-partial-contact-research-v1.json")
    results = {}
    for mode in ("baseline", "candidate"):
        _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "participant_contact_replay", "mode": mode})
        raw_job = Path(original["jobs"][mode]["job"])
        ball = RecordedBall(raw_job)
        settings = replace(config, output_root=str(OUT / mode / "jobs"),
            corroborated_detail=replace(config.corroborated_detail, partial_contact_enabled=mode == "candidate"),
            processing=replace(config.processing, max_frames=700), tracking=replace(config.tracking, enabled=False),
            classification=replace(config.classification, enabled=False), global_analysis=replace(config.global_analysis, enabled=False),
            render=replace(config.render, enabled=False))
        with patch.object(CorroboratedDetailDetector, "from_config", return_value=ball):
            job = run_analysis(source, settings, detector=people)
        predictions = []
        for line in (job / "detections.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["label"] != "ball" or row.get("track_id") is None or row["frame_index"] not in mapping:
                continue
            b = row["bbox"]
            predictions.append({"image_id": mapping[row["frame_index"]], "category_id": 1, "score": row["confidence"],
                "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
        metrics = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
        results[mode] = {"job": str(job), "manifest_sha256": sha256_file(job / "manifest.json"), "metrics": metrics}
        print(mode, {key: metrics[key] for key in ("true_positives", "false_positives", "false_negatives")},
              "partial", metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"], flush=True)
    _write_json_atomic(OUT / "report.json", {"results": results, "source_sha256": sha256_file(source),
        "people_cache_sha256": sha256_file(PEOPLE / "detections.jsonl"),
        "method": "Actual current ball-detector observations with recorded person boxes >=.35; current field, body/foot and association gates replayed equally in both arms.",
        "limits": "Not fresh person inference, not a player accuracy benchmark. Old person cache NMS .65; current default .70. Reused Chelsea development labels."})
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "recorded_participant_contact_checks_complete"})


if __name__ == "__main__":
    main()
