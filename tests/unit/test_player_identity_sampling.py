import numpy as np
import pytest

from football_vision.training.player_identity_sampling import sample_identity_moments


def test_mirrored_views_cannot_count_as_independent_source_moments():
    identities = np.repeat(np.arange(8), 12)
    frames = np.tile(np.repeat(np.arange(6), 2), 8)
    indices, targets = sample_identity_moments(identities, frames, rng=np.random.default_rng(42))
    assert len(indices) == 32
    assert np.array_equal(targets, identities[indices])
    for identity in np.unique(targets):
        assert len(set(frames[indices[targets == identity]])) == 4


def test_single_frame_copies_are_not_sufficient_training_views():
    with pytest.raises(ValueError, match="distinct source moments"):
        sample_identity_moments(
            np.repeat(np.arange(8), 4), np.zeros(32), rng=np.random.default_rng(42)
        )


def test_sampling_is_deterministic_for_same_seed():
    ids = np.repeat(np.arange(10), 5)
    frames = np.tile(np.arange(5), 10)
    a = sample_identity_moments(ids, frames, rng=np.random.default_rng(19))
    b = sample_identity_moments(ids, frames, rng=np.random.default_rng(19))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
