"""Exploratory .40 threshold for strong detections. No change to weak recovery."""

import sys

import replay_large_v19 as replay
import score_large_v19 as score

if __name__ == "__main__":
    replay.OUT = score.OUT = replay.RAW_DIR / "threshold40"
    replay.OUT.mkdir(exist_ok=True)
    for m in replay.CLIPS:
        if not sys.argv[1:] or m in sys.argv[1:]:
            replay.run(m, threshold=0.40)
            score.evaluate(m)
