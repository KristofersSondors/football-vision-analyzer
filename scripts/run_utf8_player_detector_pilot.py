"""Exact pilot retry: change console encoding only; retain failed run artifacts."""

import json
import shutil
import sys

import pilot_football_player_detector as pilot

from football_vision.pipeline import sha256_file


def main():
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    original = pilot.OUT
    target = original.with_name("player-detector-pilot-v2")
    target.mkdir(exist_ok=False)
    for filename in ["locked-plan.json", "dataset-ledger.json", "dataset-summary.json"]:
        shutil.copy2(original / filename, target / filename)
    shutil.copytree(original / "dataset", target / "dataset")
    (target / "retry-provenance.json").write_text(
        json.dumps(
            {
                "original": str(original),
                "same_plan_sha256": sha256_file(original / "locked-plan.json"),
                "same_ledger_sha256": sha256_file(original / "dataset-ledger.json"),
                "only_runtime_change": "stdout/stderr UTF-8 with replacement fallback",
                "failed_attempt_preserved": True,
                "training_settings_changed": False,
            },
            indent=2,
        )
    )
    pilot.OUT = target
    pilot.train()


if __name__ == "__main__":
    main()
