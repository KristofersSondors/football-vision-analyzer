from __future__ import annotations

import json

from football_vision import cli


def test_prepare_ball_cli_keeps_legacy_defaults(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_prepare(video, output, **kwargs):
        captured.update({"video": video, "output": output, **kwargs})
        return output

    monkeypatch.setattr(cli, "prepare_annotation_batch", fake_prepare)

    assert cli.main(["prepare-ball-annotations", "source.mp4", str(tmp_path / "batch")]) == 0
    assert captured["interval_seconds"] == 0.2
    assert captured["maximum_images"] == 150
    assert captured["task"] == "ball"
    assert captured["sampling_plan"] is None


def test_prepare_ball_cli_accepts_a_sampling_plan_but_not_legacy_sampling_flags(
    monkeypatch, tmp_path
) -> None:
    captured = {}

    def fake_prepare(video, output, **kwargs):
        captured.update(kwargs)
        return output

    monkeypatch.setattr(cli, "prepare_annotation_batch", fake_prepare)
    plan = tmp_path / "plan.json"

    assert (
        cli.main(
            [
                "prepare-ball-annotations",
                "source.mp4",
                str(tmp_path / "batch"),
                "--sampling-plan",
                str(plan),
            ]
        )
        == 0
    )
    assert captured["sampling_plan"] == plan
    assert (
        cli.main(
            [
                "prepare-ball-annotations",
                "source.mp4",
                str(tmp_path / "batch-2"),
                "--sampling-plan",
                str(plan),
                "--max-images",
                "5",
            ]
        )
        == 1
    )


def test_prelabel_ball_cli_builds_a_class_zero_checkpoint_config(
    monkeypatch, tmp_path
) -> None:
    captured = {}

    def fake_prelabel(batch, **kwargs):
        captured.update({"batch": batch, **kwargs})
        return {"images": 1, "proposals": 1}

    monkeypatch.setattr(cli, "prelabel_annotation_batch", fake_prelabel)
    checkpoint = tmp_path / "checkpoint.pth"

    assert (
        cli.main(
            [
                "prelabel-ball-annotations",
                str(tmp_path / "batch"),
                "--checkpoint",
                str(checkpoint),
                "--resolution",
                "896",
                "--threshold",
                "0.2",
                "--max-proposals-per-image",
                "5",
            ]
        )
        == 0
    )
    config = captured["detector_config"]
    assert config.checkpoint_path == str(checkpoint.resolve())
    assert config.expected_class_names == ["ball"]
    assert config.inference_resolution == 896
    assert config.class_map == {0: "ball_proposal"}
    assert config.class_thresholds == {0: 0.2}
    assert captured["threshold"] == 0.2
    assert captured["maximum_proposals_per_image"] == 5


def test_prelabel_ball_cli_reads_the_ball_detector_from_a_pipeline_config(
    monkeypatch, tmp_path
) -> None:
    captured = {}

    def fake_prelabel(batch, **kwargs):
        captured.update(kwargs)
        return {"images": 1, "proposals": 0}

    monkeypatch.setattr(cli, "prelabel_annotation_batch", fake_prelabel)
    config_path = tmp_path / "pipeline.json"
    config_path.write_text(
        json.dumps(
            {
                "ball_detector": {
                    "backend": "rfdetr",
                    "model_size": "small",
                    "checkpoint_path": "models/checkpoints/ball.pth",
                    "expected_class_names": ["ball"],
                    "inference_resolution": 896,
                    "threshold": 0.7,
                    "class_map": {"0": "ball"},
                    "class_thresholds": {"0": 0.7},
                }
            }
        ),
        encoding="utf-8",
    )

    assert (
        cli.main(
            [
                "prelabel-ball-annotations",
                str(tmp_path / "batch"),
                "--detector-config",
                str(config_path),
            ]
        )
        == 0
    )
    assert captured["detector_config"].class_map == {0: "ball"}
    assert captured["threshold"] == 0.7


def test_prelabel_ball_cli_requires_resolution_with_an_explicit_checkpoint(
    monkeypatch, tmp_path
) -> None:
    called = False

    def fake_prelabel(batch, **kwargs):
        nonlocal called
        called = True
        return {"images": 0, "proposals": 0}

    monkeypatch.setattr(cli, "prelabel_annotation_batch", fake_prelabel)

    assert (
        cli.main(
            [
                "prelabel-ball-annotations",
                str(tmp_path / "batch"),
                "--checkpoint",
                str(tmp_path / "checkpoint.pth"),
            ]
        )
        == 1
    )
    assert called is False


def test_draft_ball_cli_keeps_machine_defaults_separate_from_reviews(
    monkeypatch, tmp_path
) -> None:
    captured = {}

    def fake_generate(batch, **kwargs):
        captured.update({"batch": batch, **kwargs})
        return {"images": 4, "visible_box_drafts": 3}

    monkeypatch.setattr(cli, "generate_ball_review_drafts", fake_generate)
    output = tmp_path / "drafts.json"

    assert (
        cli.main(
            [
                "draft-ball-annotations",
                str(tmp_path / "batch"),
                "--output",
                str(output),
                "--replace",
                "--anchor-score",
                "0.75",
                "--dominant-anchor-score-margin",
                "0.05",
                "--exclude-track-seed",
                "181",
                "--exclude-track-seed",
                "540",
                "--force-proposal",
                "836",
                "--force-no-box",
                "377",
                "--max-interpolation-frames",
                "1",
            ]
        )
        == 0
    )
    assert captured["output_path"] == output
    assert captured["replace"] is True
    assert captured["config"].anchor_score == 0.75
    assert captured["config"].dominant_anchor_score_margin == 0.05
    assert captured["config"].excluded_track_seed_annotation_ids == (181, 540)
    assert captured["config"].forced_proposal_annotation_ids == (836,)
    assert captured["config"].forced_no_box_image_ids == (377,)
    assert captured["config"].maximum_interpolation_frames == 1
