import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from football_vision.detection.ball_crop_verifier import extract_ball_crop
from football_vision.detection.partial_ball_verifier import (
    PartialBallCropVerifier,
    crop_pair,
    extract_tight_crop,
    score_partial_features,
)
from football_vision.training.integrity import sha256_file
from football_vision.training.partial_verifier import fit_partial_head, partial_sample_weights


def test_tight_crop_pair_is_finite_at_boundaries():
    frame = np.zeros((32, 60, 3), np.uint8)
    frame[:12, :12] = 255
    pair = crop_pair(frame, [0, 0, 4, 5])
    assert pair.shape == (2, 96, 96, 3) and pair.max() == 255
    assert np.array_equal(pair[1], extract_ball_crop(frame, [0, 0, 4, 5]))
    for box in ([0, 0, -1, 4], [0, 0, float("nan"), 4], [1, 2]):
        with pytest.raises(ValueError):
            extract_tight_crop(frame, box)


def test_extra_crop_views_do_not_add_parent_or_source_mass():
    records = [{"group": "partial", "source": "a", "parent": "p1"},
               {"group": "partial", "source": "a", "parent": "p1"},
               {"group": "partial", "source": "a", "parent": "p2"},
               {"group": "partial", "source": "b", "parent": "p3"},
               {"group": "negative", "source": "a", "parent": "n1"}]
    weights = partial_sample_weights(records, {"partial": .5, "negative": .5})
    assert weights[:2].sum() == weights[2]
    assert weights[:3].sum() == weights[3]
    assert weights[:4].sum() == weights[4]
    with pytest.raises(ValueError):
        partial_sample_weights(records, {"partial": .5})


def test_probe_trains_without_validation_inputs():
    x = torch.tensor([[-2.], [-1.], [1.], [2.]])
    state, losses = fit_partial_head(x, torch.tensor([0., 0., 1., 1.]), torch.ones(4), steps=120)
    scores = ((x - state["mean"]) / state["std"]) @ state["weight"].T + state["bias"]
    assert scores.flatten().gt(0).tolist() == [False, False, True, True]
    assert losses[-1]["weighted_train_loss"] < losses[0]["weighted_train_loss"]


def test_partial_verifier_is_checksum_bound_and_empty_input_never_guesses(tmp_path, monkeypatch):
    import football_vision.detection.partial_ball_verifier as module

    state = {"weight": torch.zeros((1, 1024)), "bias": torch.zeros(1),
             "mean": torch.zeros(1024), "std": torch.ones(1024)}
    path = tmp_path / "head.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="checksum"):
        PartialBallCropVerifier(path, "unused", expected_head_sha256="0" * 64,
                                expected_backbone_sha256="0" * 64)

    class DummyFeatures:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, pairs):
            return torch.zeros((len(pairs), 1024))

    monkeypatch.setattr(module, "PartialBallFeatures", DummyFeatures)
    verifier = PartialBallCropVerifier(path, "unused", expected_head_sha256=sha256_file(path),
                                      expected_backbone_sha256="0" * 64)
    frame = np.zeros((32, 32, 3), np.uint8)
    assert verifier.score_boxes(frame, []) == []
    assert verifier.score_boxes(frame, [[3, 3, 4, 4]]) == [.5]
    state["std"][0] = 0
    torch.save(state, path)
    with pytest.raises(ValueError, match="Invalid"):
        PartialBallCropVerifier(path, "unused", expected_head_sha256=sha256_file(path),
                                expected_backbone_sha256="0" * 64)


def test_context_control_uses_only_the_unchanged_context_feature_half():
    state = {"weight": torch.ones((1, 512)), "bias": torch.zeros(1),
             "mean": torch.zeros(512), "std": torch.ones(512)}
    x = torch.cat((torch.full((2, 512), 10.), torch.zeros((2, 512))), dim=1)
    assert score_partial_features(state, x) == [.5, .5]
