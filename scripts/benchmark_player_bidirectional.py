"""Predeclared two-pass player identity controls on already exposed engineering clips."""

import json
from pathlib import Path

import numpy as np

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
SOURCES = {
    "first": (BASE / "recovery-reid-strict-v1", 0),
    "later": (BASE / "recovery-reid-confirmation-v2", 4500),
    "exposed-check": (BASE / "tracklet-linking-confirmation-v1", 5250),
}
OUT = BASE / "bidirectional-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    (OUT / "locked-plan.json").write_text(
        json.dumps(
            {
                "sources": {key: [start, start + 250] for key, (_, start) in SOURCES.items()},
                "source_sha256": {
                    key: sha256_file(path / "baseline/detections.jsonl")
                    for key, (path, _) in SOURCES.items()
                },
                "arms": ["backward", "consensus", "consensus-motion"],
                "minimum_support": 4,
                "minimum_agreement": 0.85,
                "motion_linking": {
                    "maximum_gap_seconds": 0.8,
                    "maximum_prediction_error_heights": 0.4,
                },
                "new_temporal_confirmation": [5750, 6000],
                "selection": "No IDF1/HOTA/IDSW regression in any of three exposed clips; "
                "matched coverage >=99%, unmatched people <=105%; total IDF1 gain >=0.01 "
                "or total switches reduced >=10%. Highest sum IDF1 wins; no final-test claim.",
            },
            indent=2,
        )
    )
    all_rows = {}
    for key, (path, start) in SOURCES.items():
        forward = [
            Detection.from_dict(json.loads(line))
            for line in (path / "baseline/detections.jsonl").read_text().splitlines()
        ]
        backward = reverse_player_tracks(
            forward, config.tracking, frame_rate=25, frames=list(range(start, start + 250))
        )
        consensus, audit = consensus_player_aliases(forward, backward)
        enhanced, motion_audit = link_player_tracklets(
            consensus, TrackletLinkConfig(maximum_gap_seconds=0.8)
        )
        rows = {
            "baseline": forward,
            "backward": backward,
            "consensus": consensus,
            "consensus-motion": enhanced,
        }
        all_rows[key] = rows
        for arm, data in rows.items():
            folder = OUT / key / arm
            folder.mkdir(parents=True)
            (folder / "detections.jsonl").write_text(
                "".join(json.dumps(row.to_dict()) + "\n" for row in data)
            )
        (OUT / key / "consensus-audit.json").write_text(json.dumps(audit, indent=2))
        (OUT / key / "motion-audit.json").write_text(json.dumps(motion_audit, indent=2))
    gt = np.loadtxt(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=",")
    report = {}
    for key, (_, start) in SOURCES.items():
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in range(start, start + 250)
        }
        report[key] = {
            arm: evaluate_identities(
                rows,
                truth,
                list(range(start, start + 250)),
                trackeval_root=ROOT / "outputs/dependencies/TrackEval",
            )
            for arm, rows in all_rows[key].items()
        }
    passing = []
    for arm in ["backward", "consensus", "consensus-motion"]:
        ok = all(
            report[k][arm]["IDF1"] >= report[k]["baseline"]["IDF1"]
            and report[k][arm]["HOTA"] >= report[k]["baseline"]["HOTA"]
            and report[k][arm]["IDSW"] <= report[k]["baseline"]["IDSW"]
            and report[k][arm]["CLR_TP"] >= 0.99 * report[k]["baseline"]["CLR_TP"]
            and report[k][arm]["CLR_FP"] <= 1.05 * report[k]["baseline"]["CLR_FP"]
            for k in SOURCES
        )
        gain = sum(
            report[k][arm]["IDF1"] - report[k]["baseline"]["IDF1"] for k in SOURCES
        ) >= 0.01 or sum(report[k][arm]["IDSW"] for k in SOURCES) <= 0.9 * sum(
            report[k]["baseline"]["IDSW"] for k in SOURCES
        )
        if ok and gain:
            passing.append(arm)
    report["selected"] = (
        max(passing, key=lambda a: sum(report[k][a]["IDF1"] for k in SOURCES)) if passing else None
    )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: {
                    a: {m: v[m] for m in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]}
                    for a, v in report[k].items()
                }
                for k in SOURCES
            }
            | {"selected": report["selected"]},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
