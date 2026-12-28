from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from football_vision.common.config import DetectorConfig, load_config
from football_vision.ingestion import probe_video
from football_vision.pipeline import run_analysis
from football_vision.training import (
    BallDraftConfig,
    generate_ball_review_drafts,
    prelabel_annotation_batch,
    prepare_annotation_batch,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="football-vision",
        description="Analyze supported single-camera football video.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser("probe", help="Validate a video and display its metadata")
    probe.add_argument("video", type=Path)

    analyze = subparsers.add_parser("analyze", help="Run the first-stage detection pipeline")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--config", type=Path, default=None, help="JSON configuration file")
    analyze.add_argument("--ball-controls", type=Path,
                         help="Saved active-ball selections; enables human-directed tracking")

    prepare = subparsers.add_parser(
        "prepare-annotations", help="Extract a football-role annotation image batch"
    )
    prepare.add_argument("video", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--interval-seconds", type=float, default=2.0)
    prepare.add_argument("--max-images", type=int, default=30)

    prepare_ball = subparsers.add_parser(
        "prepare-ball-annotations",
        help="Extract a dense one-class football annotation image batch",
    )
    prepare_ball.add_argument("video", type=Path)
    prepare_ball.add_argument("output", type=Path)
    prepare_ball.add_argument("--interval-seconds", type=float, default=None)
    prepare_ball.add_argument("--max-images", type=int, default=None)
    prepare_ball.add_argument(
        "--sampling-plan",
        type=Path,
        default=None,
        help="JSON plan containing targeted time segments and explicit timestamps",
    )

    prelabel = subparsers.add_parser(
        "prelabel-annotations", help="Add unreviewed RF-DETR person-box proposals to a batch"
    )
    prelabel.add_argument("batch", type=Path)
    prelabel.add_argument("--threshold", type=float, default=0.15)

    prelabel_ball = subparsers.add_parser(
        "prelabel-ball-annotations",
        help="Add unreviewed COCO sports-ball proposals to a ball batch",
    )
    prelabel_ball.add_argument("batch", type=Path)
    prelabel_ball.add_argument("--threshold", type=float, default=None)
    prelabel_ball.add_argument("--max-proposals-per-image", type=int, default=3)
    prelabel_ball.add_argument("--replace-unreviewed", action="store_true")
    prelabel_source = prelabel_ball.add_mutually_exclusive_group()
    prelabel_source.add_argument(
        "--detector-config",
        type=Path,
        help="Pipeline JSON whose ball_detector section points to a trained checkpoint",
    )
    prelabel_source.add_argument(
        "--checkpoint",
        type=Path,
        help="Trained one-class ball checkpoint (requires --resolution)",
    )
    prelabel_ball.add_argument(
        "--resolution",
        type=int,
        help="Inference resolution for an explicitly supplied checkpoint",
    )

    draft_ball = subparsers.add_parser(
        "draft-ball-annotations",
        help="Create non-reviewed temporal defaults for human ball review",
    )
    draft_ball.add_argument("batch", type=Path)
    draft_ball.add_argument("--output", type=Path, default=None)
    draft_ball.add_argument("--replace", action="store_true")
    draft_ball.add_argument("--anchor-score", type=float, default=0.75)
    draft_ball.add_argument("--dominant-anchor-score-margin", type=float, default=None)
    draft_ball.add_argument(
        "--exclude-track-seed",
        type=int,
        action="append",
        default=[],
        help="Proposal annotation ID on a known spare/distractor track (repeatable)",
    )
    draft_ball.add_argument(
        "--force-proposal",
        type=int,
        action="append",
        default=[],
        help="Proposal annotation ID to use as the exact final machine draft (repeatable)",
    )
    draft_ball.add_argument(
        "--force-no-box",
        type=int,
        action="append",
        default=[],
        help="Image ID whose exact final machine draft must have no box (repeatable)",
    )
    draft_ball.add_argument("--max-interpolation-frames", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "probe":
            print(json.dumps(probe_video(args.video).to_dict(), indent=2, sort_keys=True))
            return 0
        if args.command == "analyze":
            config = load_config(args.config)
            result_dir = run_analysis(args.video, config, ball_controls_path=args.ball_controls)
            print(f"Analysis completed: {result_dir}")
            return 0
        if args.command == "prepare-annotations":
            batch_dir = prepare_annotation_batch(
                args.video,
                args.output,
                interval_seconds=args.interval_seconds,
                maximum_images=args.max_images,
            )
            print(f"Annotation batch prepared: {batch_dir}")
            return 0
        if args.command == "prepare-ball-annotations":
            if args.sampling_plan is not None and (
                args.interval_seconds is not None or args.max_images is not None
            ):
                raise ValueError(
                    "--sampling-plan cannot be combined with --interval-seconds or --max-images"
                )
            batch_dir = prepare_annotation_batch(
                args.video,
                args.output,
                interval_seconds=(
                    args.interval_seconds if args.interval_seconds is not None else 0.2
                ),
                maximum_images=args.max_images if args.max_images is not None else 150,
                task="ball",
                sampling_plan=args.sampling_plan,
            )
            print(f"Ball annotation batch prepared: {batch_dir}")
            return 0
        if args.command == "prelabel-annotations":
            summary = prelabel_annotation_batch(args.batch, threshold=args.threshold)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.command == "prelabel-ball-annotations":
            if args.resolution is not None and args.checkpoint is None:
                raise ValueError("--resolution requires --checkpoint")
            if args.checkpoint is not None and args.resolution is None:
                raise ValueError("--checkpoint requires --resolution")
            detector_config = None
            if args.detector_config is not None:
                configured_pipeline = load_config(args.detector_config)
                detector_config = configured_pipeline.ball_detector
                if detector_config is None:
                    raise ValueError(
                        "--detector-config needs a non-empty ball_detector section"
                    )
            elif args.checkpoint is not None:
                detector_config = DetectorConfig(
                    backend="rfdetr",
                    model_size="small",
                    checkpoint_path=str(args.checkpoint.expanduser().resolve()),
                    expected_class_names=["ball"],
                    inference_resolution=args.resolution,
                    threshold=args.threshold if args.threshold is not None else 0.15,
                    class_map={0: "ball_proposal"},
                    class_thresholds={
                        0: args.threshold if args.threshold is not None else 0.15
                    },
                )
            threshold = (
                args.threshold
                if args.threshold is not None
                else detector_config.threshold
                if detector_config is not None
                else 0.15
            )
            summary = prelabel_annotation_batch(
                args.batch,
                threshold=threshold,
                maximum_proposals_per_image=args.max_proposals_per_image,
                replace_unreviewed=args.replace_unreviewed,
                detector_config=detector_config,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.command == "draft-ball-annotations":
            summary = generate_ball_review_drafts(
                args.batch,
                output_path=args.output,
                replace=args.replace,
                config=BallDraftConfig(
                    anchor_score=args.anchor_score,
                    dominant_anchor_score_margin=args.dominant_anchor_score_margin,
                    excluded_track_seed_annotation_ids=tuple(args.exclude_track_seed),
                    forced_proposal_annotation_ids=tuple(args.force_proposal),
                    forced_no_box_image_ids=tuple(args.force_no_box),
                    maximum_interpolation_frames=args.max_interpolation_frames,
                ),
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
