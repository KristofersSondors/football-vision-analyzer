"""New-source-ID lookahead protocol; retain the first pair-only failed screen."""

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import benchmark_player_lookahead as benchmark

from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/lookahead-player-fragments-v1"


def configuration(**kwargs):
    return replace(LookaheadConfig(**kwargs), maximum_missing_seconds=0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    args = parser.parse_args()
    # Only the local benchmark's injected research resolver changes. No package,
    # dependency, selected pipeline or source observations are patched.
    benchmark.OUT = OUT
    benchmark.LookaheadConfig = configuration
    benchmark.resolve_player_lookahead = resolve_fragment_lookahead
    if args.stage == "prepare":
        benchmark.prepare()
        path = OUT / "locked-plan.json"
        plan = json.loads(path.read_text())
        plan["hypothesis"] = (
            "Bounded two-target beam assigns actual observations, including newly born IDs, "
            "to pre-encounter trajectories. It does not require the original pair IDs to survive. "
            "The maximum missing allowance is .8s in both delayed arms; all other gains/margins "
            "and 0/1/2s delays are unchanged. At most eight path hypotheses, one-to-one observations, "
            "stable separated outgoing evidence and a competing-path margin are required. "
            "Existing third-person interference abstains. Current-frame permutations are bijective. "
            "No boxes/confidences are changed and no untracked detection becomes tracked. "
            "This is a new development protocol after inspecting the first screen, not independent validation."
        )
        for source in [
            Path(__file__),
            ROOT / "src/football_vision/tracking/lookahead_fragments.py",
            ROOT / "tests/unit/test_player_fragment_lookahead.py",
        ]:
            relative = source.relative_to(ROOT)
            target = OUT / "source-snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            plan["source_sha256"][relative.as_posix()] = sha256_file(source)
        path.write_text(json.dumps(plan, indent=2))
    else:
        sys.argv = [str(Path(__file__)), "screen"]
        benchmark.main()


if __name__ == "__main__":
    main()
