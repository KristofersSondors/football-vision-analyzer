"""Export an optional, fixed-camera, two-pass repair of an existing player job."""

import argparse
from pathlib import Path

from football_vision.tracking.offline_player_repair import repair_player_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--fixed-camera",
        action="store_true",
        help="Confirm fixed-camera footage; other camera motion is unvalidated",
    )
    args = parser.parse_args()
    print(repair_player_job(args.job, args.output, fixed_camera=args.fixed_camera), flush=True)


if __name__ == "__main__":
    main()
