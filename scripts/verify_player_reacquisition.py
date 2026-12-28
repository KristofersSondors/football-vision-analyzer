"""Verify all offline recovery controls without claiming streaming causality."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import benchmark_learned_player_reacquisition as experiment
import numpy as np
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file


def main():
    plan = experiment.checked_plan()
    target = experiment.OUT / "verification-v2"
    target.mkdir(exist_ok=False)
    report = json.loads((experiment.OUT / "screen/comparison.json").read_text())
    receipts = []
    for name, spec in plan["sources"].items():
        source = read_rows(Path(plan["inputs"][name]["forward"]["path"]))
        maps = {
            model: experiment.appearance_maps(name, plan, model, source) for model in plan["models"]
        }
        frames = list(range(spec["start"], spec["stop"]))
        truth = truth_for(spec["labels"], frames)
        for gap, profile in plan["profiles"].items():
            for model in plan["models_to_compare"]:
                arm = f"{model}-{gap}"
                rows, audit = experiment.run_arm(source, profile, model, maps, plan)
                expected = read_rows(experiment.OUT / "screen" / name / (arm + ".jsonl"))
                expected_audit = json.loads(
                    (experiment.OUT / "screen" / name / (arm + "-audit.json")).read_text()
                )
                # JSON stringifies integer identity-map keys. Compare the same
                # serialised representation used by the original frozen writer.
                canonical_audit = json.loads(json.dumps(audit))
                if rows != expected or canonical_audit != expected_audit:
                    raise ValueError("Offline recovery outputs/audit did not reproduce")
                if any(
                    replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id)
                    != before
                    for before, after in zip(source, rows, strict=True)
                ):
                    raise ValueError("Recovery altered or fabricated a measured observation")
                metrics = evaluate_identities(
                    rows,
                    truth,
                    frames,
                    trackeval_root=experiment.ROOT / "outputs/dependencies/TrackEval",
                )
                if any(
                    not np.isclose(metrics[k], report["clips"][name][arm][k], atol=1e-12, rtol=0)
                    for k in METRICS
                ):
                    raise ValueError("Offline recovery official metric replay differs")
                receipts.append(
                    {
                        "source": name,
                        "arm": arm,
                        "exact_outputs_and_audit": True,
                        "official_metrics_reproduced": True,
                        "measured_fields_preserved": True,
                    }
                )
        print("Verified all eight recovery arms:", name, flush=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "results": receipts,
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Sixteen exact source/arm output/audit and official-metric replays on exposed data. Offline identity aliases use future measured endpoints and do not provide streaming causal-prefix guarantees. No new-time or unseen-match confirmation was consumed.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
