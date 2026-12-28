from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from football_vision.tracking.reid_experiment import DescriptorExperimentTracker
from football_vision.tracking.sportsreid import match_sports_head
from scripts.prepare_sportsreid_osnet import numeric_numpy_scalar, safe_checkpoint


def test_sports_head_preserves_signed_descriptor_and_loaded_layers():
    linear, normalization = nn.Linear(512, 512), nn.BatchNorm1d(512)
    normalization.eval()
    model = SimpleNamespace(
        use_intermediate_pools=False,
        feature_dim=512,
        fc=nn.Sequential(linear, normalization, nn.ReLU()),
    )
    sample = torch.randn(3, 512)
    expected = normalization(linear(sample))
    match_sports_head(model)
    assert list(model.fc) == [linear, normalization]
    assert torch.equal(model.fc(sample), expected)
    assert (model.fc(sample) < 0).any()


@pytest.mark.parametrize("bad", ["pool", "width", "head"])
def test_unexpected_model_graph_cannot_be_silently_treated_as_sportsreid(bad):
    model = SimpleNamespace(
        use_intermediate_pools=bad == "pool",
        feature_dim=256 if bad == "width" else 512,
        fc=nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU()),
    )
    if bad == "head":
        model.fc = nn.Identity()
    with pytest.raises(ValueError, match="graph"):
        match_sports_head(model)


def test_tensor_checkpoint_load_is_restricted_and_preserves_tensors(tmp_path):
    path = tmp_path / "tensor.pt"
    tensors = {"weight": torch.arange(6).reshape(2, 3)}
    torch.save({"state_dict": tensors, "epoch": 10}, path)
    actual = safe_checkpoint(path)
    assert torch.equal(actual["state_dict"]["weight"], tensors["weight"])


class UnreviewedMetadata:
    def __reduce__(self):
        return print, ("This callback must not execute",)


def test_unreviewed_checkpoint_callable_is_rejected_without_execution(tmp_path, capsys):
    path = tmp_path / "unreviewed.pt"
    torch.save({"state_dict": {"w": torch.ones(1)}, "extra": UnreviewedMetadata()}, path)
    with pytest.raises(ValueError, match="unreviewed globals"):
        safe_checkpoint(path)
    assert not capsys.readouterr().out


def test_reviewed_numpy_metadata_support_is_numeric_only():
    for dtype in [np.dtype("float32"), np.dtype("float64")]:
        value = numeric_numpy_scalar(dtype, np.asarray(1.5, dtype=dtype).tobytes())
        assert value == 1.5
    with pytest.raises(ValueError, match="numeric"):
        numeric_numpy_scalar(np.dtype("object"), b"not permitted")


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_research_association_rejects_invalid_appearance_gate(threshold):
    with pytest.raises(ValueError, match="threshold"):
        DescriptorExperimentTracker(
            dependency_root=Path("missing"), weights=Path("missing"), appearance_threshold=threshold
        )


def test_research_tracker_never_silently_calls_another_encoder():
    tracker = object.__new__(DescriptorExperimentTracker)
    tracker.with_reid = True
    with pytest.raises(ValueError, match="no encoder fallback"):
        tracker.update([], timestamp_seconds=0, embeddings=None)
