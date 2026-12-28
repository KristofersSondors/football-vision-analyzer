"""Offline cross-ID background rejection for 25 fps fixed-camera clips."""

import numpy as np
from scipy.spatial import cKDTree

from football_vision.tracking.observed_gap_trial import group


def recurring_scene(rows, foreground):
    """Return a rejection mask. Require weak evidence, recurrence and local stillness."""
    drop = np.zeros(len(rows), bool)
    mid = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    weak = (foreground > 0) & (foreground < 0.5) & (rows[:, 5] < 0.75) & (height > 0)
    candidates = np.flatnonzero(weak)
    if len(candidates) < 75:
        return drop
    tree = cKDTree(mid[candidates])
    # Is the player moving through this location? Preserve such observations.
    for ix in group(rows, 6).values():
        ix = np.array(ix)
        time = rows[ix, 0]
        for j in np.flatnonzero(weak[ix]):
            i = ix[j]
            radius = 0.22 * height[i]
            hits = tree.query_ball_point(mid[i], radius)
            if len(hits) < 75:
                continue
            local = ix[slice(*np.searchsorted(time, [time[j] - 12, time[j] + 13]))]
            if len(local) < 8 or np.mean(weak[local]) < 0.7:
                continue
            if np.mean(np.linalg.norm(mid[local] - mid[i], axis=1) <= radius) < 0.85:
                continue
            near = candidates[hits]
            near = near[np.abs(height[near] - height[i]) <= 0.25 * height[i]]
            if len(near) < 75:
                continue
            frames = np.unique(rows[near, 0])
            if len(frames) < 75 or frames[-1] - frames[0] < 250:
                continue
            # At least two IDs must contribute sustained evidence.
            counts = np.unique(rows[near, 6], return_counts=True)[1]
            if (counts >= 12).sum() >= 2:
                drop[i] = True
    return drop
