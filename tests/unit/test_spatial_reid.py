import numpy as np
import pytest
import torch
from torch import nn

from football_vision.tracking.spatial_reid import (
    SpatialDescriptorHead,
    combine_spatial,
    spatial_pools,
)


def neck():
    result = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
    return result.eval()


def test_spatial_pool_keeps_vertical_order_and_reproduces_global_average():
    maps = torch.arange(8.0).reshape(1, 1, 8, 1).repeat(2, 3, 1, 2)
    global_values, parts = spatial_pools(maps)
    assert torch.equal(global_values, maps.mean((2, 3)))
    assert torch.equal(parts[0, :, 0], torch.tensor([0.5, 2.5, 4.5, 6.5]))


def test_combined_descriptor_has_unit_length_and_declared_cosine_mass():
    global_values = torch.tensor([[1.0, 0], [1.0, 0]])
    parts = torch.tensor([[[1.0, 0]] * 4, [[0.0, 1]] * 4])
    values = combine_spatial(global_values, parts)
    assert torch.allclose(values.norm(dim=1), torch.ones(2))
    assert torch.allclose(values[0] @ values[1], torch.tensor(0.5))
    assert not torch.allclose(values[0], values[1])


@pytest.mark.parametrize("kind", ["nan", "zero", "misaligned", "bad-mass"])
def test_invalid_descriptors_fail_closed(kind):
    global_values, parts = torch.ones(2, 8), torch.ones(2, 4, 8)
    if kind == "nan":
        parts[0, 0, 0] = float("nan")
    if kind == "zero":
        parts[0, 1] = 0
    if kind == "misaligned":
        parts = parts[:1]
    with pytest.raises(ValueError):
        combine_spatial(global_values, parts, global_mass=np.inf if kind == "bad-mass" else 0.5)


def test_global_control_and_initial_signed_heads_match_original_neck():
    head = neck()
    module = SpatialDescriptorHead(head)
    x, parts = torch.randn(3, 8), torch.randn(3, 4, 8)
    expected = torch.nn.functional.normalize(head(x), dim=1)
    assert torch.equal(module(x, parts, mode="global"), expected)
    expected_parts = torch.stack([head(parts[:, i]) for i in range(4)], dim=1)
    assert torch.equal(module(x, parts), combine_spatial(head(x), expected_parts))
    assert not any(p.requires_grad for p in module.global_head.parameters())
    assert all(p.requires_grad for p in module.region_heads.parameters())


def test_training_mode_cannot_accidentally_change_running_statistics():
    module = SpatialDescriptorHead(neck()).train()
    with pytest.raises(ValueError, match="running statistic"):
        module(torch.randn(3, 8), torch.randn(3, 4, 8))


def test_non_spatial_and_too_short_maps_are_rejected():
    with pytest.raises(ValueError):
        spatial_pools(torch.ones(2, 8))
    with pytest.raises(ValueError):
        spatial_pools(torch.ones(2, 8, 3, 4))


def test_pools_and_descriptor_handle_empty_frame_without_fabricating_a_player():
    global_values, parts = spatial_pools(torch.empty(0, 8, 8, 4))
    assert combine_spatial(global_values, parts).shape == (0, 40)
