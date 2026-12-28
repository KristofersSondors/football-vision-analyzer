"""A synthetic identity flicker during a camera pan. No video or model files needed."""

import numpy as np

from football_vision.tracking.temporary_identity import proposals, resolve


def simulate(same_player):
    frames = np.arange(16)
    left = 120 + 6 * frames
    # Frame, bounding box (x1, y1, x2, y2), confidence, track ID.
    rows = np.column_stack(
        (
            frames,
            left,
            100 + frames,
            left + 35,
            170 + frames,
            np.full(16, 0.9),
            np.where(frames == 7, 42, 9),
        )
    )
    # Motion transforms are measured on half-resolution images.
    camera = [{"transform": [[1, 0, 2], [0, 1, 0]]} for _ in frames]
    appearance = np.tile([1.0, 0.0], (16, 1))
    if not same_player:
        appearance[7] = [0.0, 1.0]
    jobs = list(proposals(rows, camera, appearance))
    fixed, edits = resolve(rows, jobs, "run")
    assert np.array_equal(rows[:, :6], fixed[:, :6])
    assert len(edits) == int(same_player)
    assert fixed[7, 6] == (9 if same_player else 42)
    return rows, fixed


if __name__ == "__main__":
    for same in (True, False):
        before, after = simulate(same)
        print("Appearance agrees" if same else "Appearance differs")
        for label, x in [("Before", before), ("After ", after)]:
            print(label, " ".join(f"{int(i):2}" for i in x[:, 6]))
