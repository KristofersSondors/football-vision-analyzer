"""Run the same CPU checks locally and on GitHub Actions."""

import subprocess
import sys
from pathlib import Path


def run(*args):
    subprocess.run([sys.executable, *args], cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == "__main__":
    run("examples/identity_demo.py")
    run(
        "-m",
        "pytest",
        "-q",
        "tests/test_return_repair.py",
        "tests/test_detector_first.py",
        "tests/test_temporary_identity.py",
        "tests/test_temporal_crossing.py",
        "tests/test_global_identity.py",
        "tests/test_global_paths.py",
        "tests/test_visual_identity.py",
        "tests/test_pitch_roles.py",
        "tests/test_precision_v44.py",
    )
    run("benchmarks/summarize.py")
