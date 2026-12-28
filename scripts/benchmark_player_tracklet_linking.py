"""Fixed motion-linking controls; no publisher labels enter identity repair."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
SOURCES = {
    "first": (BASE / "recovery-reid-strict-v1", 0),
    "later": (BASE / "recovery-reid-confirmation-v2", 4500),
}
PROFILES = {
    "short-tight": TrackletLinkConfig(
        maximum_gap_seconds=0.24, maximum_prediction_error_heights=0.25
    ),
    "medium-tight": TrackletLinkConfig(
        maximum_gap_seconds=0.48, maximum_prediction_error_heights=0.4
    ),
    "long-tight": TrackletLinkConfig(maximum_gap_seconds=0.8, maximum_prediction_error_heights=0.4),
}


def passes(candidate, baseline):
    return (
        candidate["IDF1"] >= baseline["IDF1"]
        and candidate["HOTA"] >= baseline["HOTA"]
        and candidate["IDSW"] < baseline["IDSW"]
        and candidate["CLR_TP"] >= baseline["CLR_TP"] * 0.99
        and candidate["CLR_FP"] <= baseline["CLR_FP"] * 1.05
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "tracklet-linking-v1")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "locked-plan.json").write_text(
        json.dumps(
            {
                "profiles": {k: asdict(v) for k, v in PROFILES.items()},
                "development": {k: [start, start + 250] for k, (_, start) in SOURCES.items()},
                "new_temporal_confirmation": [5250, 5500],
                "selection": "Must improve IDSW and not decrease IDF1/HOTA in BOTH existing windows; "
                "no observations added, removed or altered. Rank passing controls by summed IDF1.",
                "source_sha256": {
                    k: sha256_file(p / "baseline/detections.jsonl") for k, (p, _) in SOURCES.items()
                },
                "limits": "Same-match engineering; no genuinely unseen match or final-test claims.",
            },
            indent=2,
        )
    )
    all_rows = {}
    for segment, (folder, start) in SOURCES.items():
        source = [
            Detection.from_dict(json.loads(line))
            for line in (folder / "baseline/detections.jsonl").read_text().splitlines()
        ]
        all_rows[segment] = {"baseline": source}
        for name, config in PROFILES.items():
            linked, audit = link_player_tracklets(source, config)
            for a, b in zip(source, linked, strict=True):
                if replace(b, track_id=a.track_id, raw_track_id=a.raw_track_id) != a:
                    raise ValueError("An observation was changed beyond its audited identity alias")
            target = out / segment / name
            target.mkdir(parents=True)
            (target / "detections.jsonl").write_text(
                "".join(json.dumps(r.to_dict()) + "\n" for r in linked)
            )
            (target / "link-audit.json").write_text(json.dumps(audit, indent=2))
            all_rows[segment][name] = linked
    # Repair is complete before evaluation identities are read.
    gt = np.loadtxt(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=",")
    report = {}
    for segment, (_, start) in SOURCES.items():
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in range(start, start + 250)
        }
        report[segment] = {
            name: evaluate_identities(
                rows,
                truth,
                list(range(start, start + 250)),
                trackeval_root=ROOT / "outputs/dependencies/TrackEval",
            )
            for name, rows in all_rows[segment].items()
        }
        for name in PROFILES:
            report[segment][name]["passed"] = passes(
                report[segment][name], report[segment]["baseline"]
            )
    passing = [name for name in PROFILES if all(report[seg][name]["passed"] for seg in SOURCES)]
    report["selected"] = (
        max(passing, key=lambda n: sum(report[s][n]["IDF1"] for s in SOURCES)) if passing else None
    )
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
