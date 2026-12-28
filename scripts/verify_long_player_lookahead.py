"""Replay continuous inputs, every delay arm and old committed prefixes exactly."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_long_player_lookahead import OUT, ROOT, locked_plan
from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_adaptive import resolve_adaptive_lookahead
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

TARGET = OUT / "verification"
METRICS = [
    "IDF1",
    "IDTP",
    "IDFP",
    "IDFN",
    "HOTA",
    "AssA",
    "DetA",
    "IDSW",
    "Frag",
    "CLR_TP",
    "CLR_FN",
    "CLR_FP",
    "tracked_observations",
    "evaluated_frames",
]


def read_rows(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def main():
    TARGET.mkdir(exist_ok=False)
    plan = locked_plan()
    report = json.loads((OUT / "screen/comparison.json").read_text())
    adaptive = OUT / "adaptive"
    adaptive_plan = json.loads((adaptive / "locked-plan.json").read_text())
    adaptive_report = json.loads((adaptive / "screen/comparison.json").read_text())
    if adaptive_plan["sources"] != plan["sources"]:
        raise ValueError("Adaptive sources differ from the fixed-window protocol")
    for relative, expected in adaptive_plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Adaptive code changed after lock")
    reference = {k: v for k, v in plan["arms"]["0"].items() if k != "seconds"}
    if any(
        {k: v for k, v in parameters.items() if k != "seconds"} != reference
        for parameters in plan["arms"].values()
    ):
        raise ValueError("Parameters beyond lookahead seconds differ")
    receipts, prefix_checks = [], []
    for name, spec in plan["sources"].items():
        folder = OUT / "inputs" / name
        manifest = json.loads((folder / "manifest.json").read_text())
        for filename, key in [
            ("raw-detections.jsonl", "raw_sha256"),
            ("detections.jsonl", "filtered_sha256"),
            ("forward.jsonl", "forward_sha256"),
        ]:
            if sha256_file(folder / filename) != manifest[key]:
                raise ValueError("Continuous observation cache changed")
        config = load_config(ROOT / spec["config"])
        raw, filtered = (
            load_batches(folder / "raw-detections.jsonl"),
            load_batches(folder / "detections.jsonl"),
        )
        cached = load_batches(Path(spec["reuse_raw"]))
        frames = list(range(spec["start"], spec["stop"]))
        if sorted(raw) != frames or sorted(filtered) != frames:
            raise ValueError("Continuous source frames are missing or reordered")
        if any(raw[f] != cached[f] for f in frames[:250]):
            raise ValueError("Existing raw prefix was not reused exactly")
        width, height = (3840, 1906) if name.startswith("night") else (4096, 1080)
        field = PitchRegionFilter(config.field_filter, width=width, height=height)
        reproduced_inputs = {
            f: prepare_observations(raw[f], config, field_filter=field) for f in frames
        }
        if reproduced_inputs != filtered:
            raise ValueError("Field filter/NMS inputs not reproduced")
        baseline, _ = run_arm(filtered, {}, config, "bytetrack")
        if baseline != read_rows(folder / "forward.jsonl"):
            raise ValueError("Extended ByteTrack admission not reproduced")
        truth = truth_for(spec["labels"], frames)
        old_name = "first" if name.startswith("night") else "day-existing-confirm-3250"
        for arm, parameters in plan["arms"].items():
            result, audit = resolve_fragment_lookahead(
                baseline, frames=frames, frame_rate=25, config=LookaheadConfig(**parameters)
            )
            if result != read_rows(OUT / "screen" / name / f"lookahead-{arm}.jsonl"):
                raise ValueError("Delayed identity result not reproduced")
            if audit["maximum_future_evidence_seconds"] > float(arm) + 1e-9:
                raise ValueError("Lookahead exceeded requested horizon")
            if any(
                replace(after, track_id=before.track_id) != before
                for before, after in zip(baseline, result, strict=True)
            ):
                raise ValueError("An observed coordinate/score/field flag changed")
            metrics = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            expected = report["clips"][name][arm]
            if any(not np.isclose(metrics[k], expected[k], atol=1e-12, rtol=0) for k in METRICS):
                raise ValueError("Official metric result differs")
            if arm in {"1", "2"}:
                previous = read_rows(
                    OUT.parent
                    / "lookahead-player-fragments-v1/screen"
                    / old_name
                    / f"lookahead-{arm}.jsonl"
                )
                finalized = spec["start"] + 249 - 25 * int(arm)
                if [d for d in result if d.frame_index <= finalized] != [
                    d for d in previous if d.frame_index <= finalized
                ]:
                    raise ValueError(
                        "New context altered an already finalized old short-clip prefix"
                    )
                prefix_checks.append(
                    {"source": name, "delay": arm, "old_finalized_prefix_equal": True}
                )
            receipts.append(
                {
                    "source": name,
                    "delay": arm,
                    "exact_predictions": True,
                    "official_metrics_reproduced": True,
                    "full_horizon_available": any("decision_frame" in e for e in audit["events"]),
                }
            )
        result, audit = resolve_adaptive_lookahead(
            baseline,
            frames=frames,
            frame_rate=25,
            config=LookaheadConfig(**adaptive_plan["config"]),
            horizons=tuple(adaptive_plan["horizons"]),
        )
        if result != read_rows(adaptive / "screen" / name / "detections.jsonl"):
            raise ValueError("Adaptive identity result not reproduced")
        saved_audit = json.loads((adaptive / "screen" / name / "audit.json").read_text())
        if audit != {k: v for k, v in saved_audit.items() if k != "resolver_seconds"}:
            raise ValueError("Adaptive encounter decisions not reproduced")
        if any(
            replace(after, track_id=before.track_id) != before
            for before, after in zip(baseline, result, strict=True)
        ):
            raise ValueError("Adaptive output changed measured coordinates/scores")
        for event in audit["events"]:
            for attempt in event["attempts"]:
                lag = (attempt["decision_frame"] - event["start_frame"]) / 25
                if lag != attempt["seconds"] or lag > 10:
                    raise ValueError("Adaptive attempt exceeded its declared horizon")
            if event["accepted"] and (
                not event["attempts"][-1]["accepted"]
                or any(a["accepted"] for a in event["attempts"][:-1])
            ):
                raise ValueError("Adaptive did not accept the earliest clear deadline")
        metrics = evaluate_identities(
            result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        if any(
            not np.isclose(metrics[k], adaptive_report["clips"][name][k], atol=1e-12, rtol=0)
            for k in METRICS
        ):
            raise ValueError("Adaptive official metric result differs")
        receipts.append(
            {
                "source": name,
                "delay": "adaptive-1-2-3-5-10",
                "exact_predictions": True,
                "exact_decision_audit": True,
                "official_metrics_reproduced": True,
                "bounded_future": True,
            }
        )
        print("Verified all six horizons:", name, flush=True)
    paths = [
        Path(__file__),
        ROOT / "scripts/benchmark_long_player_lookahead.py",
        ROOT / "tests/unit/test_player_long_lookahead.py",
        ROOT / "tests/integration/test_long_player_lookahead.py",
        ROOT / "src/football_vision/tracking/lookahead.py",
        ROOT / "src/football_vision/tracking/lookahead_fragments.py",
        ROOT / "scripts/benchmark_adaptive_long_lookahead.py",
        ROOT / "src/football_vision/tracking/lookahead_adaptive.py",
        ROOT / "tests/unit/test_adaptive_player_lookahead.py",
    ]
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        destination = TARGET / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    (TARGET / "verification.json").write_text(
        json.dumps(
            {
                "results": receipts,
                "result_count": len(receipts),
                "old_committed_prefix_checks": prefix_checks,
                "only_delay_parameter_varied": True,
                "source_measurements_unchanged": True,
                "source_sha256": hashes,
                "final_reserve_opened": False,
                "default_changed": False,
                "limits": "Two thirty-second source-game development extensions, not independent final tests. "
                "Exact cached prediction replay, not independent second neural inference.",
            },
            indent=2,
        )
    )
    print("Reproduced", len(receipts), "long-window results", flush=True)


if __name__ == "__main__":
    main()
