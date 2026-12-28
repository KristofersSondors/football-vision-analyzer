"""Predeclared long-context controls using existing motion and offline repair methods."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

from benchmark_long_player_lookahead import OUT as LONG
from benchmark_long_player_lookahead import ROOT, locked_plan
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates, load_batches

from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks
from football_vision.tracking.motion_candidates import MotionCandidateTracker
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

OUT = LONG.parent / "long-motion-repair-v1"
ARMS = ["cbiou-small", "cbiou-gated", "cbiou-recent", "short-links", "bidirectional-links"]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    previous = locked_plan()
    OUT.mkdir(exist_ok=False)
    plan = {
        "sources": previous["sources"],
        "arms": ARMS,
        "linking": asdict(TrackletLinkConfig(maximum_gap_seconds=0.8)),
        "buffers": [0.15, 0.30],
        "source_sha256": {},
        "hypothesis": "Post-ReID-failure control, not threshold tuning: compare already implemented "
        "small-buffer C-BIoU, threshold-aware and recent-first association, and existing measured-only "
        "short-link/bidirectional repair on the longer continuous observations. All parameters unchanged "
        "from their existing research implementations. No neural training or new detections.",
        "selection": "Each clip IDF1/HOTA nondecreasing, switches no worse, TP>=99%, FP<=105% vs causal. "
        "Require macro IDF1 gain>=.01 or summed IDSW<=90%. Highest macro IDF1 passing. "
        "Then both prospective time checks AND every previously exposed ten-second lookahead window "
        "must pass same no-regression guards before recommending a selected product preset.",
        "fresh_if_passes": [
            {"source": "day-3250-3999", "start": 4000, "stop": 4750},
            {"source": "night-0-749", "start": 3000, "stop": 3250},
        ],
        "limits": "Development extensions, not unseen games. Earlier small-buffer method had one "
        "short-window HOTA regression, so new long-window averages cannot erase that counterevidence. "
        "No ball, labels, source presets, training splits or final118577 changes. "
        "Offline methods may change identity/raw-identity metadata only and cannot fill hidden positions.",
    }
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/motion_candidates.py",
        ROOT / "src/football_vision/tracking/bidirectional.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
        ROOT / "src/football_vision/tracking/association.py",
    ]:
        relative = path.relative_to(ROOT)
        dest = OUT / "source-snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        plan["source_sha256"][relative.as_posix()] = sha256_file(path)
    write_json(OUT / "locked-plan.json", plan)


def check_plan():
    locked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Motion/repair control changed after lock")
    return plan


def run_arm(arm, batches, forward, frames, config, plan):
    audit = {}
    if arm.startswith("cbiou"):
        tracker = MotionCandidateTracker(
            config.tracking,
            frame_rate=25,
            buffer_first=plan["buffers"][0],
            buffer_second=plan["buffers"][1],
            gated_assignment=arm == "cbiou-gated",
            recency_cascade=arm == "cbiou-recent",
        )
        result = []
        for frame, batch in batches.items():
            result.extend(tracker.update(batch, timestamp_seconds=frame / 25))
    else:
        base = forward
        if arm == "bidirectional-links":
            reverse = reverse_player_tracks(forward, config.tracking, frame_rate=25, frames=frames)
            base, audit = consensus_player_aliases(forward, reverse)
        result, links = link_player_tracklets(base, TrackletLinkConfig(**plan["linking"]))
        audit["short_links"] = links
    return result, audit


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    control = json.loads((LONG / "screen/comparison.json").read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = load_batches(LONG / "inputs" / name / "detections.jsonl")
        forward = read_rows(LONG / "inputs" / name / "forward.jsonl")
        frames = list(range(spec["start"], spec["stop"]))
        config = load_config(ROOT / spec["config"])
        sources = {d.detection_id: d for batch in batches.values() for d in batch}
        predictions = {}
        for arm in plan["arms"]:
            rows, audit = run_arm(arm, batches, forward, frames, config, plan)
            for d in rows:
                original = sources[d.detection_id]
                if (
                    replace(d, track_id=original.track_id, raw_track_id=original.raw_track_id)
                    != original
                ):
                    raise ValueError("Motion/repair altered a measured field")
            predictions[arm] = rows
            (folder / f"{arm}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
            write_json(folder / f"{arm}-audit.json", audit)
        truth, metrics = truth_for(spec["labels"], frames), {}
        for arm, rows in predictions.items():
            metrics[arm] = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            metrics[arm]["guards"] = gates(control["clips"][name]["0"], metrics[arm])
            print(
                name,
                arm,
                {k: metrics[arm][k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        report["clips"][name] = metrics
    aggregate, passing = {}, []
    for arm in plan["arms"]:
        metrics = [c[arm] for c in report["clips"].values()]
        aggregate[arm] = {
            "macro_mean_IDF1": sum(v["IDF1"] for v in metrics) / len(metrics),
            "sum_IDSW": sum(v["IDSW"] for v in metrics),
        }
        if all(all(v["guards"].values()) for v in metrics) and (
            aggregate[arm]["macro_mean_IDF1"] >= control["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * control["aggregate"]["0"]["sum_IDSW"]
        ):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing, key=lambda arm: aggregate[arm]["macro_mean_IDF1"], default=None
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("SELECTED", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else screen(check_plan())
