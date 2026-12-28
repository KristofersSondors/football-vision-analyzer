"""Run each phase in its own process to release GPU memory."""

import json
import subprocess
import sys
from pathlib import Path

OUT = Path("outputs/player-tracking/hard-large-v21")


def pipeline():
    import os

    os.environ["PYTHONIOENCODING"] = "utf-8"
    for task in ("train_v21.py", "infer_v21.py", "run_v21.py"):
        if (
            task.startswith("train")
            and (OUT / "status.json").exists()
            and json.loads((OUT / "status.json").read_text())["status"] == "trained"
        ):
            continue
        subprocess.run(
            [sys.executable, "-u", "scripts/" + task, *(["score"] if task == "run_v21.py" else [])],
            check=True,
        )


def evaluate():
    import replay_large_v19 as replay
    import score_large_v19 as score

    replay.OUT = replay.RAW_DIR = score.OUT = OUT
    replay.WEIGHT = OUT / "training/best.pth"
    for m in replay.CLIPS:
        replay.run(m)
        score.evaluate(m)


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        evaluate()
    else:
        pipeline()
