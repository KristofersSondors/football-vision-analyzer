"""Create an isolated weight-interpolation experiment; never change live models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Output already exists; refusing to overwrite")

    incumbent = torch.load(args.incumbent, map_location="cpu", weights_only=False)
    candidate = torch.load(args.candidate, map_location="cpu", weights_only=False)
    old = incumbent["model"]
    new = candidate["model"]
    if list(old) != list(new):
        raise ValueError("Checkpoint parameter names differ")
    merged = {}
    changed = 0
    for name, tensor in old.items():
        other = new[name]
        if tensor.shape != other.shape or tensor.dtype != other.dtype:
            raise ValueError(f"Incompatible parameter {name}")
        if tensor.is_floating_point():
            merged[name] = torch.lerp(tensor, other, args.alpha)
            changed += 1
        elif torch.equal(tensor, other):
            merged[name] = tensor.clone()
        else:
            raise ValueError(f"Non-floating parameter changed: {name}")

    output = {
        "model": merged,
        "args": incumbent["args"],
        "model_config": incumbent["model_config"],
        "model_name": incumbent["model_name"],
        "rfdetr_version": incumbent["rfdetr_version"],
        "experiment": "isolated_weight_interpolation_not_promoted",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    report = {
        "incumbent": str(args.incumbent.resolve()),
        "candidate": str(args.candidate.resolve()),
        "alpha": args.alpha,
        "output": str(args.output.resolve()),
        "incumbent_sha256": sha256_file(args.incumbent),
        "candidate_sha256": sha256_file(args.candidate),
        "output_sha256": sha256_file(args.output),
        "floating_parameters_interpolated": changed,
        "production_model_changed": False,
    }
    _write_json_atomic(args.output.with_suffix(".json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
