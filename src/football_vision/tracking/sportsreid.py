"""Optional football-trained OSNet research encoder; never a default tracker.

Uses the existing optional AGPL BoxMOT runtime. Original remote checkpoints must
first be tensor-only sanitized; deployment terms remain a separate review.
"""

from pathlib import Path

from football_vision.pipeline import sha256_file


def match_sports_head(model):
    """Match the authors' signed Linear+BN descriptor, not standard final ReLU."""
    from torch import nn

    if (
        model.use_intermediate_pools
        or model.feature_dim != 512
        or not isinstance(model.fc, nn.Sequential)
        or len(model.fc) != 3
        or [type(layer) for layer in model.fc] != [nn.Linear, nn.BatchNorm1d, nn.ReLU]
    ):
        raise ValueError("Unexpected OSNet graph; cannot assume SportsReID parity")
    model.fc = nn.Sequential(model.fc[0], model.fc[1])
    return model


def load_sports_backend(*, weights: Path, expected_sha256: str, dependency_root: Path):
    import sys

    import torch

    if not weights.is_file() or sha256_file(weights) != expected_sha256:
        raise ValueError("Provide the checksum-bound tensor-only sports model")
    if not torch.cuda.is_available():
        raise RuntimeError("Local GPU required; no cloud fallback")
    for folder in [dependency_root / "reid-runtime", dependency_root / "BoxMOT"]:
        if not folder.is_dir():
            raise ValueError("Existing optional research encoder dependencies missing")
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from boxmot.reid.backends.pytorch_backend import PyTorchBackend

    # Only a local tensor-only export is passed to the legacy runtime loader.
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("model_name") != "osnet_x1_0" or not all(
        isinstance(v, torch.Tensor) for v in checkpoint["state_dict"].values()
    ):
        raise ValueError("Expected a sanitized OSNet-x1.0 descriptor export")
    backend = PyTorchBackend(weights, torch.device("cuda:0"), half=False, preprocess="resize")
    match_sports_head(backend.model)
    report = backend.model.checkpoint_load_report
    if report.tensor_coverage != 1 or report.numel_coverage != 1:
        raise ValueError("Not every inference tensor was loaded")
    backend.model.eval()
    return backend
