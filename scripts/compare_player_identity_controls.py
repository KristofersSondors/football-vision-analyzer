"""Fixed cached detector controls; ground-truth identities are evaluation-only."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import ByteTrackAdapter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/player-high-detail-night/20261028T095128Z-a6e2d315b6"
OUT = ROOT / "outputs/player-tracking/identity-controls-v1"
VARIANTS = {
    "baseline": ("xyxy", 0.5, 0.08),
    "centre-size": ("xcycwh", 0.5, 0.08),
    "centre-scale": ("xcycsr", 0.5, 0.08),
    "centre-recovery": ("xcycwh", 0.5, 0.03),
    "nms-040": ("xyxy", 0.4, 0.08),
    "nms-030": ("xyxy", 0.3, 0.08),
}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "plan.json").write_text(json.dumps(VARIANTS, indent=2))
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    cache = []
    for line in (SOURCE / "raw-detections.jsonl").read_text().splitlines():
        item = json.loads(line)
        raw = [Detection.from_dict(r) for r in item["detections"]]
        accepted, _ = gate.partition(raw)
        cache.append(accepted)
    # Run tracking without loading annotation identities.
    for name, (representation, nms, match) in VARIANTS.items():
        tracker = ByteTrackAdapter(
            replace(
                config.tracking, state_representation=representation, minimum_iou_threshold=match
            ),
            frame_rate=25,
        )
        target = OUT / name
        target.mkdir()
        rows = []
        for index, raw in enumerate(cache):
            rows.extend(
                tracker.update(
                    class_aware_nms(raw, iou_threshold=nms), timestamp_seconds=index / 25
                )
            )
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
        )
        state = dict(manifest)
        state["configuration"] = config.to_dict()
        state["configuration"]["tracking"] = asdict(tracker._config)
        state["development_control"] = {"state": representation, "nms": nms, "match_iou": match}
        (target / "manifest.json").write_text(json.dumps(state, indent=2))
    # Only the evaluator gets the publisher's identities.
    ground_truth = np.loadtxt(
        ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=","
    )
    truth = {
        frame: [
            (int(i), [x, y, x + w, y + h])
            for _, i, x, y, w, h, *_ in ground_truth[ground_truth[:, 0] == frame]
        ]
        for frame in range(250)
    }
    report = {}
    for name in VARIANTS:
        rows = [
            Detection.from_dict(json.loads(line))
            for line in (OUT / name / "detections.jsonl").read_text().splitlines()
        ]
        report[name] = evaluate_identities(
            rows, truth, list(range(250)), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                name: {k: result[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]}
                for name, result in report.items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
