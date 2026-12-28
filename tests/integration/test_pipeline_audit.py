import json

import cv2
import numpy as np
import pytest

from football_vision.common.config import (
    DetectorConfig,
    FieldFilterConfig,
    GlobalAnalysisConfig,
    PipelineConfig,
    ProcessingConfig,
    RenderConfig,
    TeamClassificationConfig,
    TrackingConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.context.profile import profile_video
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.pipeline import _finalize_detections, _render_final_video, run_analysis


class PersonDetector:
    name = "audit-person"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        return [Detection(str(frame_index), frame_index, timestamp_seconds, "player",
                          0.9, BoundingBox(40, 20, 60, 70))]


def test_rejected_uncertain_person_stays_exported_but_is_not_rendered_or_counted(
    sample_video, tmp_path, monkeypatch
):
    drawn = []

    def draw(frame, detections, **kwargs):
        drawn.extend(detections)
        return frame

    monkeypatch.setattr("football_vision.pipeline.draw_detections", draw)
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        processing=ProcessingConfig(max_frames=3),
        tracking=TrackingConfig(minimum_consecutive_frames=1),
        classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False),
        field_filter=FieldFilterConfig(
            enabled=True, include_uncertain=False,
            normalized_polygon=[[0, 0], [1, 0], [1, 70 / 90], [0, 70 / 90]],
        ),
        render=RenderConfig(show_untracked=True),
    )
    job = run_analysis(sample_video, config, detector=PersonDetector())
    records = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    manifest = json.loads((job / "manifest.json").read_text())
    assert len(records) == 3
    assert all(row["participant_status"] == "uncertain" for row in records)
    assert all(not row["field_filter_accepted"] for row in records)
    assert any(row["track_id"] is not None for row in records)
    assert not drawn
    assert manifest["summaries"]["team_label_counts"] == {}
    assert manifest["counters"]["excluded_uncertain_field_observations"] == 3
    assert manifest["counters"]["excluded_off_field_observations"] == 0


def test_scene_cut_starts_new_person_identity_even_without_rendering(tmp_path):
    path = tmp_path / "cut.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
    assert writer.isOpened()
    for index in range(8):
        writer.write(np.full((90, 160, 3), 0 if index < 4 else 255, dtype=np.uint8))
    writer.release()
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        tracking=TrackingConfig(minimum_consecutive_frames=1),
        classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False),
        render=RenderConfig(enabled=False),
    )
    job = run_analysis(path, config, detector=PersonDetector())
    rows = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    before = {row["track_id"] for row in rows if row["frame_index"] < 4} - {None}
    after = {row["track_id"] for row in rows if row["frame_index"] >= 4} - {None}
    assert before and after and before.isdisjoint(after)
    manifest = json.loads((job / "manifest.json").read_text())
    assert manifest["counters"]["camera_scene_cuts"] == 1
    assert manifest["summaries"]["scene_cut_frames"] == [4]


def test_whole_video_profile_covers_end_when_budget_is_limited(sample_video):
    metadata = probe_video(sample_video)
    profile = profile_video(sample_video, metadata, GlobalAnalysisConfig(scan_fps=10, maximum_samples=3))
    assert profile["sampled_frame_indices"] == [0, 5, 11]
    assert profile["covered_duration_seconds"] == 1.1
    assert profile["sampling_budget_limited"]
    assert profile["effective_sample_spacing_frames"] == [5, 6]
    assert profile["requested_samples"] == 3
    assert profile["failed_samples"] == 0
    assert not profile["truncated"]


def test_invalid_frame_limit_is_rejected_before_reading(sample_video):
    with pytest.raises(ValueError, match="max_frames"):
        list(iter_video_frames(sample_video, max_frames=0))


def test_render_fails_when_second_decode_cannot_reproduce_analyzed_frame_count(
    sample_video, tmp_path, monkeypatch
):
    packets = list(iter_video_frames(sample_video, max_frames=1))
    monkeypatch.setattr("football_vision.pipeline.iter_video_frames", lambda *a, **kw: iter(packets))
    records = tmp_path / "detections.jsonl"
    records.write_text("")
    config = PipelineConfig(
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False)
    )
    with pytest.raises(RuntimeError, match="Incomplete render"):
        _render_final_video(
            sample_video, records, tmp_path / "render.mp4", probe_video(sample_video), config,
            expected_processed_frames=2,
        )


def test_partial_decode_is_reported_and_missing_run_units_are_explicit(
    sample_video, tmp_path, monkeypatch
):
    def limited_decode(*args, **kwargs):
        yield from iter_video_frames(sample_video, every_n_frames=2, max_frames=2)

    monkeypatch.setattr("football_vision.pipeline.iter_video_frames", limited_decode)
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        processing=ProcessingConfig(every_n_frames=2),
        classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False),
    )
    job = run_analysis(sample_video, config, detector=PersonDetector())
    manifest = json.loads((job / "manifest.json").read_text())
    assert any("Partial decode" in warning for warning in manifest["warnings"])
    assert manifest["summaries"]["decode_coverage"]["expected_processed_frames"] == 6
    assert manifest["summaries"]["decode_coverage"]["actual_processed_frames"] == 2
    assert manifest["counters"]["maximum_missing_ball_run_processed_frames"] == 2
    assert manifest["counters"]["maximum_missing_ball_run_seconds"] == 0.4


def test_mixed_team_backfill_does_not_repaint_known_conflicting_observation(tmp_path):
    path = tmp_path / "detections.jsonl"
    row = Detection("d", 0, 0, "player", 0.9, BoundingBox(0, 0, 10, 10),
                    track_id=1, team_conflict=True).to_dict()
    path.write_text(json.dumps(row) + "\n")
    _finalize_detections(path, {1: ("France", 0.4, True)}, {}, ball_label="ball")
    assert json.loads(path.read_text())["team_label"] == "unknown"
    # A confirmed reciprocal identity repair is clean and may backfill the team.
    _finalize_detections(path, {1: ("France", 0.95, False)}, {}, ball_label="ball")
    assert json.loads(path.read_text())["team_label"] == "France"
