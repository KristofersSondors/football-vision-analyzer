"""Predeclare adaptive patience before fixed long-window metrics are read."""

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from benchmark_long_player_lookahead import OUT as LONG
from benchmark_long_player_lookahead import ROOT
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_adaptive import resolve_adaptive_lookahead

OUT = LONG / "adaptive"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    args = parser.parse_args()
    if args.stage == "prepare":
        OUT.mkdir(exist_ok=False)
        sources = json.loads((LONG / "locked-plan.json").read_text())["sources"]
        plan = {
            "sources": sources,
            "horizons": [1, 2, 3, 5, 10],
            "config": asdict(LookaheadConfig(seconds=10, maximum_missing_seconds=0.8)),
            "selection": "Same per-source and meaningful-gain gates as fixed-horizon plan. "
            "Also compare against fixed1s; any difference changes patience/scheduling, not detector/guards.",
            "hypothesis": "Accept earliest clear horizon; for unresolved encounters try more future "
            "evidence, then advance by 1s. This is a separate policy, not pooled into fixed-window results. "
            "Plan written before scoring the new continuous fixed-window results.",
            "source_sha256": {
                str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
                for p in [
                    Path(__file__),
                    ROOT / "src/football_vision/tracking/lookahead_adaptive.py",
                    ROOT / "src/football_vision/tracking/lookahead_fragments.py",
                ]
            },
        }
        for relative in plan["source_sha256"]:
            target = OUT / "source-snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        (OUT / "locked-plan.json").write_text(json.dumps(plan, indent=2))
        return
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Adaptive policy changed after lock")
    fixed = json.loads((LONG / "screen/comparison.json").read_text())
    folder = OUT / "screen"
    folder.mkdir(exist_ok=False)
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        source = read_rows(LONG / "inputs" / name / "forward.jsonl")
        frames = list(range(spec["start"], spec["stop"]))
        started = time.perf_counter()
        result, audit = resolve_adaptive_lookahead(
            source,
            frames=frames,
            frame_rate=25,
            config=LookaheadConfig(**plan["config"]),
            horizons=tuple(plan["horizons"]),
        )
        audit["resolver_seconds"] = time.perf_counter() - started
        target = folder / name
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in result)
        )
        (target / "audit.json").write_text(json.dumps(audit, indent=2))
        truth = truth_for(spec["labels"], frames)
        metrics = evaluate_identities(
            result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        metrics.update(
            changed_observations=audit["changed_observations"],
            accepted_encounters=sum(e["accepted"] for e in audit["events"]),
            accepted_horizons=dict(
                Counter(e["chosen_seconds"] for e in audit["events"] if e["accepted"])
            ),
            attempted_horizons=dict(
                Counter(a["seconds"] for e in audit["events"] for a in e["attempts"])
            ),
            guards_vs_zero=gates(fixed["clips"][name]["0"], metrics),
            guards_vs_one=gates(fixed["clips"][name]["1"], metrics),
        )
        report["clips"][name] = metrics
        print(
            name,
            {
                k: metrics[k]
                for k in ["IDF1", "HOTA", "IDSW", "accepted_encounters", "accepted_horizons"]
            },
            flush=True,
        )
    aggregate = {
        "macro_mean_IDF1": sum(m["IDF1"] for m in report["clips"].values()) / len(report["clips"]),
        "sum_IDSW": sum(m["IDSW"] for m in report["clips"].values()),
    }
    safe = all(all(m["guards_vs_zero"].values()) for m in report["clips"].values())
    meaningful = (
        aggregate["macro_mean_IDF1"] >= fixed["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
        or aggregate["sum_IDSW"] <= 0.9 * fixed["aggregate"]["0"]["sum_IDSW"]
    )
    report.update(
        aggregate=aggregate, passes_predeclared_gate=safe and meaningful, default_changed=False
    )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
