"""Match-local identity batches with four genuinely different source moments."""

import numpy as np


def sample_identity_moments(identities, frames, *, rng, identities_per_batch=8, views=4):
    identities, frames = np.asarray(identities), np.asarray(frames)
    if identities.ndim != 1 or frames.shape != identities.shape:
        raise ValueError("Identity and source-moment rows must align")
    if identities_per_batch < 2 or views < 2:
        raise ValueError("Metric batches need distinct positive and negative examples")
    groups = {i: np.flatnonzero(identities == i) for i in np.unique(identities)}
    usable = [i for i, indices in groups.items() if len(np.unique(frames[indices])) >= views]
    if len(usable) < identities_per_batch:
        raise ValueError("Insufficient identities with enough distinct source moments")
    selected = rng.choice(usable, size=identities_per_batch, replace=False)
    indices, targets = [], []
    for identity in selected:
        candidates = groups[identity]
        moments = rng.choice(np.unique(frames[candidates]), size=views, replace=False)
        for moment in moments:
            indices.append(int(rng.choice(candidates[frames[candidates] == moment])))
            targets.append(int(identity))
    return np.asarray(indices), np.asarray(targets)
