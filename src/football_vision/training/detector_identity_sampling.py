"""Match-local hard-appearance sampling; no assumed jersey/team or cross-game identity labels."""

import numpy as np


def appearance_hard_batch(identities, frames, teacher, *, rng, count=8, views=4):
    identities, frames, teacher = np.asarray(identities), np.asarray(frames), np.asarray(teacher)
    if (
        identities.ndim != 1
        or frames.shape != identities.shape
        or teacher.ndim != 2
        or len(teacher) != len(frames)
        or not np.isfinite(teacher).all()
    ):
        raise ValueError("Require finite row-aligned identity/moment/appearance arrays")
    if count < 2 or views < 2:
        raise ValueError("Require multiple people and distinct source moments")
    groups = {key: np.flatnonzero(identities == key) for key in np.unique(identities)}
    usable = [key for key, indices in groups.items() if len(np.unique(frames[indices])) >= views]
    if len(usable) < count:
        raise ValueError("Insufficient identities with distinct source frames")
    centroids = np.stack([teacher[groups[key]].mean(0) for key in usable])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = np.divide(centroids, norms, out=np.zeros_like(centroids), where=norms > 1e-12)
    anchor = int(rng.integers(len(usable)))
    nearest = np.argsort(-(centroids @ centroids[anchor]), kind="stable")
    hard = [usable[anchor]] + [usable[int(i)] for i in nearest if int(i) != anchor][
        : min(3, count - 1)
    ]
    rest = [key for key in usable if key not in hard]
    chosen = hard + rng.choice(rest, size=count - len(hard), replace=False).tolist()
    indices, labels = [], []
    for key in chosen:
        rows = groups[key]
        moments = rng.choice(np.unique(frames[rows]), size=views, replace=False)
        for moment in moments:
            indices.append(int(rng.choice(rows[frames[rows] == moment])))
            labels.append(int(key))
    return np.asarray(indices), np.asarray(labels)
