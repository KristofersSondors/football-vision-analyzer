import numpy as np
import pytest
import torch

from football_vision.training.player_quality import degrade_player_crops, quality_identity_batch


def test_quality_batch_uses_distinct_moments_and_includes_hard_examples():
    ids = np.repeat(np.arange(8), 6)
    frames = np.tile(np.arange(6), 8)
    hard = frames < 2
    indices, targets = quality_identity_batch(ids, frames, hard, rng=np.random.default_rng(42))
    assert np.array_equal(targets, ids[indices])
    for identity in range(8):
        chosen = indices[targets == identity]
        assert len(set(frames[chosen])) == 4
        assert hard[chosen].sum() == 2


def test_missing_hard_examples_do_not_duplicate_views():
    ids = np.repeat(np.arange(8), 4)
    frames = np.tile(np.arange(4), 8)
    indices, _ = quality_identity_batch(
        ids, frames, np.zeros(32, bool), rng=np.random.default_rng(1)
    )
    assert len(set(indices)) == 32


def test_copying_one_moment_does_not_satisfy_temporal_support():
    with pytest.raises(ValueError):
        quality_identity_batch(
            np.repeat(np.arange(8), 4), np.zeros(32), np.ones(32), rng=np.random.default_rng(1)
        )


def test_corruptions_are_repeatable_bounded_and_do_not_mutate_the_source():
    original = torch.rand(32, 3, 64, 32)
    untouched = original.clone()
    a, receipt_a = degrade_player_crops(original, [40] * 32, rng=np.random.default_rng(42))
    b, receipt_b = degrade_player_crops(original, [40] * 32, rng=np.random.default_rng(42))
    assert torch.equal(a, b) and receipt_a == receipt_b
    assert torch.equal(original, untouched)
    assert a.shape == original.shape and a.min() >= 0 and a.max() <= 1
    assert max(r["erased_fraction"] for r in receipt_a) <= 0.21
    assert any(r["reduced_detail"] for r in receipt_a)


@pytest.mark.parametrize("height", [0, np.nan, -1])
def test_invalid_native_quality_metadata_is_rejected(height):
    with pytest.raises(ValueError):
        degrade_player_crops(torch.ones(1, 3, 64, 32), [height], rng=np.random.default_rng(42))


def test_invalid_pixel_range_is_rejected():
    with pytest.raises(ValueError):
        degrade_player_crops(torch.full((1, 3, 64, 32), 2.0), [40], rng=np.random.default_rng(42))
