"""Reproduce all contrastive and motion-control outputs, metrics and measured fields."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_contrastive_bytetrack import OUT as CONTRAST
from benchmark_contrastive_bytetrack import check_plan as contrast_plan
from benchmark_contrastive_bytetrack import run_arm as contrast_arm
from benchmark_long_motion_repair import LONG, ROOT
from benchmark_long_motion_repair import OUT as MOTION
from benchmark_long_motion_repair import check_plan as motion_plan
from benchmark_long_motion_repair import run_arm as motion_arm
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import load_batches
from benchmark_sportsreid_players import OUT as SPORTS
from benchmark_sportsreid_players import load_features
from verify_long_player_lookahead import METRICS

from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file


def main():
    target = ROOT / "outputs/player-tracking/player-followup-controls-verification-v1"
    target.mkdir(exist_ok=False)
    receipts = []
    for experiment, plan, folder in [
        ("contrastive", contrast_plan(), CONTRAST),
        ("motion", motion_plan(), MOTION),
    ]:
        report = json.loads((folder / "screen/comparison.json").read_text())
        for name, spec in plan["sources"].items():
            config = load_config(ROOT / spec["config"])
            if experiment == "contrastive":
                batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
                features = {e: load_features(e, name, batches) for e in plan["models"]}
            else:
                batches = load_batches(LONG / "inputs" / name / "detections.jsonl")
            forward = read_rows(LONG / "inputs" / name / "forward.jsonl")
            frames = list(range(spec["start"], spec["stop"]))
            measured = {d.detection_id: d for batch in batches.values() for d in batch}
            truth = truth_for(spec["labels"], frames)
            for arm in plan["arms"]:
                if experiment == "contrastive":
                    settings = plan["arms"][arm]
                    rows, _ = contrast_arm(
                        name, spec, batches, features[settings["encoder"]], settings
                    )
                else:
                    rows, _ = motion_arm(arm, batches, forward, frames, config, plan)
                if rows != read_rows(folder / "screen" / name / f"{arm}.jsonl"):
                    raise ValueError("Frozen association/repair output did not reproduce")
                for d in rows:
                    original = measured[d.detection_id]
                    if (
                        replace(d, track_id=original.track_id, raw_track_id=original.raw_track_id)
                        != original
                    ):
                        raise ValueError("Measured observation changed")
                actual = evaluate_identities(
                    rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                )
                expected = report["clips"][name][arm]
                if any(not np.isclose(actual[k], expected[k], atol=1e-12, rtol=0) for k in METRICS):
                    raise ValueError("Official metric replay differs")
                receipts.append(
                    {
                        "experiment": experiment,
                        "source": name,
                        "arm": arm,
                        "exact_predictions": True,
                        "official_metrics_reproduced": True,
                        "measurements_unchanged": True,
                    }
                )
            print(f"Verified {experiment}: {name}", flush=True)
    # Preserve the previous SportsReID verifier receipt. The integration test was
    # subsequently repaired to avoid importing loose benchmark peer modules.
    previous = SPORTS / "verification/verification.json"
    old = json.loads(previous.read_text())
    test = ROOT / "tests/integration/test_sportsreid_source_alignment.py"
    key = test.relative_to(ROOT).as_posix()
    snapshot = target / "source-snapshot" / key
    snapshot.parent.mkdir(parents=True)
    shutil.copy2(test, snapshot)
    sports_followup = {
        "previous_receipt_sha256": sha256_file(previous),
        "original_snapshot_sha256": old["source_sha256"][key],
        "current_test_sha256": sha256_file(test),
        "reason": "Collection import repair only: independent public-adapter readers instead of importing loose benchmark peer modules. No frozen model, inference, association or metric change.",
        "old_receipt_preserved": True,
    }
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "results": receipts,
                "sports_test_followup": sports_followup,
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Exact CPU cached-output and official-metric replay, not independent new detector inference or unseen-game validation.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
