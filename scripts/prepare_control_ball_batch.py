"""Prepare a separate, reviewed positive supplement from exact ball controls."""
import argparse
import json
from pathlib import Path

from football_vision.training.control_labels import prepare_control_batch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = prepare_control_batch(args.controls,args.lineage,args.registry,args.output,
                                   project_root=args.project_root)
    print(json.dumps({key:result[key] for key in ("images","annotations","negative_images","withheld_controls")},indent=2))
