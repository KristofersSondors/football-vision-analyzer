from __future__ import annotations

import argparse
import json
from pathlib import Path

from football_vision.training.materialize import (
    SPLITS,
    materialize_reviewed_ball_dataset,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare strictly reviewed football-ball data for RF-DETR"
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("data/annotations/football-ball-v1-splits.json"),
        help="Train/validation/test registry",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/football-ball-v1"),
        help="New or empty RF-DETR dataset directory",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Optional base for project-relative batch_dir entries",
    )
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        help="Splits to prepare (default: train valid)",
    )
    split_group.add_argument(
        "--include-test",
        action="store_true",
        help="Prepare train, valid, and the locked test split for final evaluation",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = materialize_reviewed_ball_dataset(
        args.registry,
        args.output,
        project_root=args.project_root,
        splits=SPLITS if args.include_test else (args.splits or ("train", "valid")),
    )
    summary = {
        split: {
            key: manifest["splits"][split][key]
            for key in ("images", "annotations", "negative_images")
        }
        for split in manifest["materialized_splits"]
    }
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "splits": summary,
                "omitted_splits": manifest["omitted_splits"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Dataset preparation blocked: {exc}") from None
