"""Locked zero/one/two-second identity experiment on identical measured boxes."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import gates

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig, resolve_player_lookahead

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "lookahead-player-v1"


def read_rows(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    OUT.mkdir(exist_ok=False)
    original = json.loads((BASE / "runtime-memory-v1/locked-plan.json").read_text())
    sources = original["sources"]
    for name, spec in sources.items():
        spec["predictions"] = str(BASE / "runtime-memory-v1" / name / "bytetrack/detections.jsonl")
        if name.startswith("day"):
            spec["predictions"] = str(
                BASE / "day-pitch-calibration-v1/screen/pitch-bytetrack.jsonl"
            )
            spec["field_filter"] = "existing-day-polygon"
        spec["predictions_sha256"] = sha256_file(Path(spec["predictions"]))
        spec["labels_sha256"] = sha256_file(Path(spec["labels"]))
    sources["day-existing-confirm-3250"] = {
        **sources["day-validation-118575"],
        "start": 3250,
        "stop": 3500,
        "predictions": str(BASE / "day-pitch-calibration-v1/confirm/pitch-bytetrack.jsonl"),
        "raw": str(BASE / "day-pitch-calibration-v1/confirm/raw-detections.jsonl"),
    }
    sources["day-existing-confirm-3250"]["predictions_sha256"] = sha256_file(
        Path(sources["day-existing-confirm-3250"]["predictions"])
    )
    files = [
        Path(__file__),
        ROOT / "src/football_vision/tracking/lookahead.py",
        ROOT / "tests/unit/test_player_lookahead.py",
    ]
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": sources,
            "arms": {
                str(seconds): asdict(LookaheadConfig(seconds=seconds)) for seconds in [0, 1, 2]
            },
            "frame_rate": 25,
            "hypothesis": "Bounded motion beam retains two pair orientations during a measured encounter. "
            "Future separation can resolve a persistent ID permutation without changing any detection. "
            "Third players, known team/role conflicts, cuts, long missing subjects, insufficient margin "
            "or incomplete horizons abstain. No minimum-gain thresholds are relaxed after scoring.",
            "selection": "Each excerpt: IDF1/HOTA nondecreasing, IDSW not increased, matched coverage "
            ">=99%, unmatched<=105%. Require actual ID corrections and either summed IDSW at least "
            "10% lower or macro mean IDF1 >=1 percentage point higher. Highest mean IDF1 passing "
            "wins; break ties by smaller delay. Then fresh-time confirmation, not automatic deployment.",
            "fresh_if_passes": {"source": "day-validation-118575", "start": 2000, "stop": 2250},
            "source_sha256": hashes,
            "selected_preset_sha256": {
                p.name: sha256_file(p)
                for p in [
                    ROOT / "configs/player-high-detail-night.json",
                    ROOT / "configs/player-high-detail-day-118575.json",
                ]
            },
            "limits": "Offline bounded-lookahead research resolver, not a streaming endpoint or general MHT. "
            "Five exposed night windows, two exposed daytime windows. Final 118577 unopened. "
            "Detector/training/ball/field filters unchanged. Synthetic tests are implementation checks only. "
            "Unmatched people include officials absent from publisher player-only truth.",
        },
    )


def evaluate_clip(spec, plan, target):
    rows = read_rows(Path(spec["predictions"]))
    frames = list(range(spec["start"], spec["stop"]))
    results, audits, metrics = {}, {}, {}
    target.mkdir(exist_ok=False)
    # Complete association without loading any ground-truth identity/position.
    for name, parameters in plan["arms"].items():
        started = time.perf_counter()
        result, audit = resolve_player_lookahead(
            rows, frames=frames, frame_rate=plan["frame_rate"], config=LookaheadConfig(**parameters)
        )
        audit["resolver_seconds"] = time.perf_counter() - started
        (target / f"lookahead-{name}.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in result)
        )
        write_json(target / f"audit-{name}.json", audit)
        results[name], audits[name] = result, audit
    truth = truth_for(spec["labels"], frames)
    for name, result in results.items():
        value = evaluate_identities(
            result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        audit = audits[name]
        value.update(
            changed_observations=audit["changed_observations"],
            accepted_encounters=sum(e["accepted"] for e in audit["events"]),
            abstention_reasons=dict(
                Counter(e["reason"] for e in audit["events"] if not e["accepted"])
            ),
            maximum_future_evidence_seconds=audit["maximum_future_evidence_seconds"],
            resolver_seconds=audit["resolver_seconds"],
        )
        metrics[name] = value
    for value in metrics.values():
        value["guards"] = gates(metrics["0"], value)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        return
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Frozen code changed")
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        if (
            sha256_file(Path(spec["predictions"])) != spec["predictions_sha256"]
            or sha256_file(Path(spec["labels"])) != spec["labels_sha256"]
        ):
            raise ValueError("Frozen observations or labels changed")
        metrics = evaluate_clip(spec, plan, target / name)
        report["clips"][name] = metrics
        print(
            name,
            {
                s: {
                    k: m[k]
                    for k in ["IDF1", "HOTA", "IDSW", "changed_observations", "accepted_encounters"]
                }
                for s, m in metrics.items()
            },
            flush=True,
        )
    passing = []
    values = list(report["clips"].values())
    for seconds in ["1", "2"]:
        safe = all(all(c[seconds]["guards"].values()) for c in values)
        fewer = sum(c[seconds]["IDSW"] for c in values) <= 0.9 * sum(c["0"]["IDSW"] for c in values)
        better = sum(c[seconds]["IDF1"] - c["0"]["IDF1"] for c in values) / len(values) >= 0.01
        exercised = sum(c[seconds]["changed_observations"] for c in values) > 0
        if safe and (fewer or better) and exercised:
            passing.append(seconds)
    report["selected_for_fresh_check"] = max(
        passing, key=lambda s: (sum(c[s]["IDF1"] for c in values), -int(s)), default=None
    )
    report["default_changed"] = False
    write_json(target / "comparison.json", report)
    print("SELECTED:", report["selected_for_fresh_check"], flush=True)


if __name__ == "__main__":
    main()
