"""Bounded development-only duplicate suppression experiment, no model training."""

import argparse
import json
from pathlib import Path

from replay_raw_tracking import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.config.read_text(encoding="utf-8"))
    results = []
    for threshold in (0.3, 0.35, 0.5, 0.65):
        candidate = json.loads(json.dumps(base))
        candidate["detector"]["nms_iou_threshold"] = threshold
        name = f"nms-{threshold}"
        config_path = args.output / f"{name}.json"
        config_path.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
        job = args.output / name
        replay(args.source_job, config_path, job, args.sample)
        result = json.loads((job / "player-development-evaluation.json").read_text())
        result.pop("track_ids_per_ground_truth_player", None)
        results.append({"nms_iou_threshold": threshold, **result})
    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
