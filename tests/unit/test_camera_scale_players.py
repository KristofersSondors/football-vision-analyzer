import numpy as np
import pytest

from football_vision.training.camera_scale_players import (
    covering_epoch_indices,
    select_camera_training_views,
)


def test_every_image_is_drawn_once_per_epoch_without_losing_replay():
    indices = covering_epoch_indices(3947, seed=20261113, epoch=0)
    assert len(indices) == len(set(indices)) == 3947
    assert sorted(indices) == list(range(3947))
    assert indices == covering_epoch_indices(3947, seed=20261113, epoch=0)
    assert indices != covering_epoch_indices(3947, seed=20261113, epoch=1)


def test_native_view_selection_rotates_but_never_invents_positive_tiles():
    truth = np.array([[0, 1, 5, 5, 10, 30], [0, 2, 55, 5, 10, 30], [0, 3, 105, 5, 10, 30]])
    bounds = [(0, 0, 50, 50), (50, 0, 100, 50), (100, 0, 150, 50), (200, 0, 250, 50)]
    assert select_camera_training_views(truth, bounds, position=0) == [0, 1]
    assert select_camera_training_views(truth, bounds, position=1) == [1, 2]
    assert select_camera_training_views(truth[:1], bounds, position=0) == [0]
    assert select_camera_training_views([], bounds, position=0) == []


@pytest.mark.parametrize("count,epoch", [(0, 0), (-1, 0), (1, -1), (True, 0)])
def test_invalid_epoch_sizes_fail_instead_of_silently_dropping_images(count, epoch):
    with pytest.raises(ValueError):
        covering_epoch_indices(count, seed=1, epoch=epoch)
