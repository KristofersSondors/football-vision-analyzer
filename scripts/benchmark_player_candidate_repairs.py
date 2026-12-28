"""Fixed offline repair composed with two near-passing motion candidates.

Development follow-up only. No changes to the original acceptance gates or repair parameters.
"""

import json

import numpy as np
from benchmark_player_motion_candidates import BASE, LABELS, ROOT, SOURCES, gates

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets


def load(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def main():
    out = BASE / "motion-candidate-repairs-v1"
    out.mkdir(exist_ok=False)
    previous = BASE / "motion-candidates-round2-v1"
    first = BASE / "motion-candidates-v3"
    arms = {"cbiou-small": first, "cbiou-medium": previous}
    plan = {
        "reason": "Near-passing C-BIoU candidates fail the later-clip HOTA guard. Test already "
        "implemented repair, unchanged, rather than relaxing that guard.",
        "arms": {k: str(p) for k, p in arms.items()},
        "modes": ["motion", "consensus-motion"],
        "repair": {"maximum_gap_seconds": 0.8, "minimum_support": 4, "minimum_agreement": 0.85},
        "reverse_backend": "ByteTrack, independent reverse control, not reverse C-BIoU",
        "previous_report_hashes": {
            p.name: sha256_file(p / "comparison.json") for p in [first, previous]
        },
        "selection": "Same all-clip nonregression, coverage and unmatched-person gates, "
        "aggregate IDF1 +0.01 or IDSW -10%; highest summed IDF1 wins.",
        "new_temporal_confirmation": [2250, 2500],
        "limits": "Repeated development on exposed training match. No unseen-game claim.",
    }
    (out / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    gt = np.loadtxt(LABELS, delimiter=",")
    report = {"clips": {}}
    for name, (_, start) in SOURCES.items():
        frames = list(range(start, start + 250))
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in frames
        }
        b = json.loads((first / "comparison.json").read_text())["clips"][name]["arms"]["baseline"]
        report["clips"][name] = {"baseline": b, "arms": {}}
        for candidate, path in arms.items():
            forward = load(path / name / candidate / "detections.jsonl")
            reverse = reverse_player_tracks(forward, config.tracking, frame_rate=25, frames=frames)
            consensus, consensus_audit = consensus_player_aliases(forward, reverse)
            for mode, source in [("motion", forward), ("consensus-motion", consensus)]:
                arm = f"{candidate}-{mode}"
                repaired, motion_audit = link_player_tracklets(
                    source, TrackletLinkConfig(maximum_gap_seconds=0.8)
                )
                target = out / name / arm
                target.mkdir(parents=True)
                (target / "detections.jsonl").write_text(
                    "".join(json.dumps(d.to_dict()) + "\n" for d in repaired)
                )
                (target / "audit.json").write_text(
                    json.dumps(
                        {
                            "consensus": consensus_audit if mode == "consensus-motion" else None,
                            "motion": motion_audit,
                        },
                        indent=2,
                    )
                )
                metrics = evaluate_identities(
                    repaired, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                )
                metrics["gates"] = gates(b, metrics)
                report["clips"][name]["arms"][arm] = metrics
                print(name, arm, {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW"]}, flush=True)
    passing = []
    for arm in report["clips"]["first"]["arms"]:
        clips = list(report["clips"].values())
        safe = all(all(c["arms"][arm]["gates"].values()) for c in clips)
        gain = sum(c["arms"][arm]["IDF1"] - c["baseline"]["IDF1"] for c in clips) >= 0.01
        switches = sum(c["arms"][arm]["IDSW"] for c in clips) <= 0.9 * sum(
            c["baseline"]["IDSW"] for c in clips
        )
        if safe and (gain or switches):
            passing.append(arm)
    report["selected_for_confirmation"] = max(
        sorted(passing),
        key=lambda a: sum(c["arms"][a]["IDF1"] for c in report["clips"].values()),
        default=None,
    )
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print("SELECTED FOR CONFIRMATION", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    main()
