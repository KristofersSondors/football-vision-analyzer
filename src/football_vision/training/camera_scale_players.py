"""Camera-sized training views and complete, non-repeating replay epochs."""

import numpy as np

from football_vision.training.expanded_players import project_player_boxes


def select_camera_training_views(rows, bounds, *, position):
    """Rotate through two nonempty native camera tiles, never zooming at a GT box."""
    eligible = [
        index for index, rectangle in enumerate(bounds) if project_player_boxes(rows, rectangle)
    ]
    if not eligible:
        return []
    return [
        eligible[(position + offset) % len(eligible)] for offset in range(min(2, len(eligible)))
    ]


def covering_epoch_indices(count, *, seed, epoch):
    if type(count) is not int or count < 1 or type(epoch) is not int or epoch < 0:
        raise ValueError("A complete epoch requires a positive dataset size and nonnegative epoch")
    return np.random.default_rng(seed + epoch * 1009).permutation(count).tolist()
