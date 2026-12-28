"""Reproduce both lookahead protocols and check non-destructive export/source lineage."""

import json
import shutil
from pathlib import Path

import numpy as np
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig, resolve_player_lookahead
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "lookahead-verification-v2"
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


def main():
    OUT.mkdir(exist_ok=False)
    receipts = []
    hardening = []
    for name, resolver in [
        ("lookahead-player-v1", resolve_player_lookahead),
        ("lookahead-player-fragments-v1", resolve_fragment_lookahead),
    ]:
        folder = BASE / name
        plan = json.loads((folder / "locked-plan.json").read_text())
        report = json.loads((folder / "screen/comparison.json").read_text())
        if report["selected_for_fresh_check"] is not None:
            raise ValueError("Unexpected selection; inspect before consuming reserved footage")
        for relative, expected in plan["source_sha256"].items():
            if sha256_file(folder / "source-snapshot" / relative) != expected:
                raise ValueError("Frozen source archive differs from locked plan")
            current = sha256_file(ROOT / relative)
            if relative.startswith("src/") and current != expected:
                if relative != "src/football_vision/tracking/lookahead_fragments.py":
                    raise ValueError("Unexpected resolver implementation change")
                hardening.append(
                    {
                        "file": relative,
                        "original_sha256": expected,
                        "current_sha256": current,
                        "change": "Veto future observations conflicting with incoming known team, "
                        "including one-subject gap branches. Recorded inputs have unknown teams; "
                        "all original outputs must still reproduce exactly.",
                    }
                )
        for filename, expected in plan["selected_preset_sha256"].items():
            if sha256_file(ROOT / "configs" / filename) != expected:
                raise ValueError("Selected detector/tracker/pitch configuration changed")
        for clip, spec in plan["sources"].items():
            if (
                sha256_file(Path(spec["predictions"])) != spec["predictions_sha256"]
                or sha256_file(Path(spec["labels"])) != spec["labels_sha256"]
            ):
                raise ValueError("Original predictions/GT changed")
            source = read_rows(Path(spec["predictions"]))
            frames = list(range(spec["start"], spec["stop"]))
            truth = truth_for(spec["labels"], frames)
            for arm, parameters in plan["arms"].items():
                rows, audit = resolver(
                    source, frames=frames, frame_rate=25, config=LookaheadConfig(**parameters)
                )
                recorded = read_rows(folder / "screen" / clip / f"lookahead-{arm}.jsonl")
                if rows != recorded or audit["maximum_future_evidence_seconds"] > float(arm):
                    raise ValueError("Prediction reproduction or bounded future access failed")
                metrics = evaluate_identities(
                    rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                )
                expected = report["clips"][clip][arm]
                if any(
                    not np.isclose(metrics[k], expected[k], atol=1e-12, rtol=0) for k in METRICS
                ):
                    raise ValueError("Official metric result was not reproduced")
                if audit["changed_observations"] != expected["changed_observations"]:
                    raise ValueError("Changed observation accounting differs")
                receipts.append(
                    {
                        "protocol": name,
                        "clip": clip,
                        "seconds": arm,
                        "identical_predictions": True,
                        "official_metrics_reproduced": True,
                    }
                )
            print("Verified", name, clip, flush=True)
    smoke = BASE / "lookahead-player-export-smoke-v2"
    audit = json.loads((smoke / "lookahead-audit.json").read_text())
    source_job = Path(audit["source_job"])
    if (
        (source_job / "detections.jsonl").read_bytes()
        != (smoke / "detections-forward-only.jsonl").read_bytes()
        or sha256_file(source_job / "detections.jsonl") != audit["source_predictions_sha256"]
        or sha256_file(source_job / "manifest.json") != audit["source_manifest_sha256"]
    ):
        raise ValueError("Completed source job changed during export")
    report = json.loads((BASE / "lookahead-player-fragments-v1/screen/comparison.json").read_text())
    aggregate = {
        arm: {
            "macro_mean_IDF1": float(np.mean([c[arm]["IDF1"] for c in report["clips"].values()])),
            "sum_IDSW": sum(c[arm]["IDSW"] for c in report["clips"].values()),
            "sum_CLR_TP": sum(c[arm]["CLR_TP"] for c in report["clips"].values()),
            "sum_CLR_FP": sum(c[arm]["CLR_FP"] for c in report["clips"].values()),
        }
        for arm in ["0", "1", "2"]
    }
    sources = [
        ROOT / "src/football_vision/tracking" / name
        for name in ["lookahead.py", "lookahead_fragments.py"]
    ]
    sources += [
        ROOT / "scripts" / name
        for name in [
            "benchmark_player_lookahead.py",
            "benchmark_player_fragment_lookahead.py",
            "resolve_player_job_lookahead.py",
            "verify_player_lookahead.py",
            "render_player_lookahead.py",
        ]
    ]
    sources += [
        ROOT / "tests/unit/test_player_lookahead.py",
        ROOT / "tests/unit/test_player_fragment_lookahead.py",
        ROOT / "tests/integration/test_lookahead_window_invariants.py",
        ROOT / "tests/unit/test_player_lookahead_export.py",
        ROOT / "tests/unit/test_player_lookahead_team_guard.py",
    ]
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    (OUT / "verification.json").write_text(
        json.dumps(
            {
                "reproduced_results": receipts,
                "reproduced_count": len(receipts),
                "fragment_protocol_aggregate": aggregate,
                "source_job_preserved": True,
                "postscreen_guard_hardening": hardening,
                "default_changed": False,
                "reserved_confirmation_consumed": False,
                "final_test_opened": False,
                "source_sha256": hashes,
                "limits": "Per-clip metrics on seven reused development/validation excerpts. "
                "Macro mean is not global IDF1. No new detector inference/training, streaming service or overall promotion.",
            },
            indent=2,
        )
    )
    print("Reproduced", len(receipts), "lookahead results", flush=True)


if __name__ == "__main__":
    main()
