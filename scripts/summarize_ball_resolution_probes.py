"""Compare inference settings, not checkpoints; leave deployment unchanged."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sources = {
        "full_896": "outputs/resolution-probe-20260912/896/report.json",
        "full_1280": "outputs/resolution-probe-20260912/1280/report.json",
        "full_plus_tiles_896": "outputs/tiled-probe-20260914/report.json",
    }
    reports = {name: json.loads((ROOT / path).read_text()) for name, path in sources.items()}
    baseline = reports["full_896"]
    for report in reports.values():
        for key in ("annotation_sha256", "dataset", "evaluation_protocol", "best_threshold"):
            if report[key] != baseline[key]:
                raise ValueError(f"Mismatched protocol: {key}")
        for key in ("checkpoint_sha256", "nms_iou_threshold"):
            if report["model"][key] != baseline["model"][key]:
                raise ValueError(f"Mismatched model: {key}")
        if report["split"] != "valid":
            raise ValueError("Development validation only")
    result = {
        "production_changed": False,
        "training_performed": False,
        "sources": sources,
        "results": {name: report["best"] for name, report in reports.items()},
        "limitation": "Repeated Chelsea development validation; not independent generalization or trajectory evaluation. Timing not measured.",
    }
    (ROOT / "outputs/tiled-probe-20260914/comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    for name, report in reports.items():
        best = report["best"]
        print(
            name,
            json.dumps(
                {k: best[k] for k in ("true_positives", "false_positives", "false_negatives", "f1")}
            ),
        )


if __name__ == "__main__":
    main()
