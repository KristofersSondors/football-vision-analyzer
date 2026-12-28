"""Optional spatial-detail descriptor experiment, not anatomical part detection."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial_pools(feature_maps, *, regions=4):
    """Keep ordered horizontal feature bands instead of only a global average."""
    if (
        feature_maps.ndim != 4
        or type(regions) is not int
        or regions < 1
        or feature_maps.shape[2] < regions
        or feature_maps.shape[3] < 1
        or not torch.isfinite(feature_maps).all()
    ):
        raise ValueError("Provide finite NCHW maps with enough spatial rows")
    global_values = feature_maps.mean(dim=(2, 3))
    parts = F.adaptive_avg_pool2d(feature_maps, (regions, 1)).squeeze(3).transpose(1, 2)
    return global_values, parts


def combine_spatial(global_values, part_values, *, global_mass=0.5):
    """Fixed cosine mass for global evidence and equally weighted ordered bands."""
    if not math.isfinite(global_mass) or not 0 <= global_mass <= 1:
        raise ValueError("Global descriptor mass must be finite in [0,1]")
    if (
        global_values.ndim != 2
        or part_values.ndim != 3
        or len(global_values) != len(part_values)
        or part_values.shape[1] < 1
        or not torch.isfinite(global_values).all()
        or not torch.isfinite(part_values).all()
    ):
        raise ValueError("Global and spatial descriptors must be finite and row aligned")
    if len(global_values) and (
        (global_values.norm(dim=1) < 1e-12).any() or (part_values.norm(dim=2) < 1e-12).any()
    ):
        raise ValueError("Zero global or band descriptor")
    global_unit = F.normalize(global_values, dim=1)
    parts_unit = F.normalize(part_values, dim=2)
    return torch.cat(
        [
            math.sqrt(global_mass) * global_unit,
            math.sqrt((1 - global_mass) / part_values.shape[1]) * parts_unit.flatten(1),
        ],
        dim=1,
    )


class SpatialDescriptorHead(nn.Module):
    """Four separate signed Linear+BN necks, initialised from one sports neck.

    The global head and all running statistics stay frozen. Uniform bands are
    approximate crop regions, not visibility labels, anatomical masks or OCR.
    """

    def __init__(self, global_head, *, regions=4):
        super().__init__()
        if (
            not isinstance(global_head, nn.Sequential)
            or [type(layer) for layer in global_head] != [nn.Linear, nn.BatchNorm1d]
            or global_head[0].in_features != global_head[0].out_features
            or type(regions) is not int
            or regions < 1
        ):
            raise ValueError("Expected the signed sports Linear+BatchNorm descriptor graph")
        self.global_head = copy.deepcopy(global_head)
        self.region_heads = nn.ModuleList([copy.deepcopy(global_head) for _ in range(regions)])
        for parameter in self.global_head.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def forward(self, global_values, part_values, *, mode="signed"):
        if part_values.ndim != 3 or part_values.shape[1] != len(self.region_heads):
            raise ValueError("Spatial pool count does not match descriptor heads")
        if self.training or any(
            module.training for module in self.modules() if isinstance(module, nn.BatchNorm1d)
        ):
            raise ValueError("This experiment freezes every BatchNorm running statistic")
        global_embedding = self.global_head(global_values)
        if mode == "global":
            return F.normalize(global_embedding, dim=1)
        if mode == "raw":
            local = part_values
        elif mode == "signed":
            local = torch.stack(
                [head(part_values[:, i]) for i, head in enumerate(self.region_heads)], dim=1
            )
        else:
            raise ValueError("Unknown spatial descriptor mode")
        return combine_spatial(global_embedding, local)
