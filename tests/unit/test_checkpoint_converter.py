from __future__ import annotations

import hashlib
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import pytest


def _load_converter():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "convert_rfdetr_checkpoint.py"
    spec = importlib.util.spec_from_file_location("convert_rfdetr_checkpoint", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTensor:
    def __init__(self, *shape: int) -> None:
        self.shape = shape


class FakeTorch:
    def __init__(self, checkpoint) -> None:
        self.checkpoint = checkpoint
        self.load_calls = []
        self.saved_payload = None

    def is_tensor(self, value) -> bool:
        return isinstance(value, FakeTensor)

    def load(self, path, **kwargs):
        self.load_calls.append((Path(path), kwargs))
        return self.checkpoint

    def save(self, payload, handle) -> None:
        self.saved_payload = payload
        pickle.dump(payload, handle)


def _write_training_config(directory: Path, **overrides) -> Path:
    document = {
        "train_config": {"class_names": ["ball"], "batch_size": 1},
        "model_config": {
            "model_name": "RFDETRSmall",
            "num_classes": 1,
            "resolution": 896,
        },
        "class_names": ["ball"],
    }
    document.update(overrides)
    path = directory / "training_config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _checkpoint(*, compiled: bool = False):
    prefix = "model._orig_mod." if compiled else "model."
    return {
        "state_dict": {
            f"{prefix}backbone.weight": FakeTensor(4, 4),
            **{f"{prefix}backbone.layer_{index}": FakeTensor(4, 4) for index in range(6)},
            f"{prefix}class_embed.weight": FakeTensor(2, 4),
            f"{prefix}class_embed.bias": FakeTensor(2),
            "criterion.empty_weight": FakeTensor(2),
        },
        "epoch": 9,
        "global_step": 123,
    }


def test_converts_safely_with_adjacent_config_and_expected_payload(tmp_path, monkeypatch) -> None:
    converter = _load_converter()
    source = tmp_path / "candidate.ckpt"
    source.write_bytes(b"trusted-lightning-checkpoint")
    _write_training_config(tmp_path)
    fake_torch = FakeTorch(_checkpoint(compiled=True))
    monkeypatch.setattr(converter, "_import_torch", lambda: fake_torch)
    monkeypatch.setattr(converter, "_rfdetr_version", lambda: "1.9.4")

    result = converter.convert_checkpoint(source)

    destination = tmp_path / "candidate.pth"
    assert destination.is_file()
    assert fake_torch.load_calls == [
        (source.resolve(), {"map_location": "cpu", "weights_only": True})
    ]
    assert set(fake_torch.saved_payload) == {
        "model",
        "args",
        "epoch",
        "global_step",
        "model_config",
        "model_name",
        "rfdetr_version",
        "converted_from_sha256",
        "training_config_sha256",
    }
    assert "backbone.weight" in fake_torch.saved_payload["model"]
    assert "_orig_mod.backbone.weight" not in fake_torch.saved_payload["model"]
    assert "class_embed.weight" in fake_torch.saved_payload["model"]
    assert "class_embed.bias" in fake_torch.saved_payload["model"]
    assert fake_torch.saved_payload["args"] == {
        "class_names": ["ball"],
        "batch_size": 1,
    }
    assert fake_torch.saved_payload["model_name"] == "RFDETRSmall"
    assert fake_torch.saved_payload["rfdetr_version"] == "1.9.4"
    assert (
        fake_torch.saved_payload["converted_from_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert result["source_state_keys"] == 10
    assert result["model_keys"] == 9
    assert result["ignored_state_keys"] == 1
    assert result["model_key_coverage"] == 0.9
    assert result["postcheck"] == {"status": "not_requested"}


def test_refuses_existing_destination_before_loading_source(tmp_path, monkeypatch) -> None:
    converter = _load_converter()
    source = tmp_path / "candidate.ckpt"
    source.write_bytes(b"source")
    destination = tmp_path / "candidate.pth"
    destination.write_bytes(b"keep me")
    _write_training_config(tmp_path)
    fake_torch = FakeTorch(_checkpoint())
    monkeypatch.setattr(converter, "_import_torch", lambda: fake_torch)

    with pytest.raises(FileExistsError, match="Destination already exists"):
        converter.convert_checkpoint(source)

    assert destination.read_bytes() == b"keep me"
    assert fake_torch.load_calls == []


def test_rejects_low_model_prefix_coverage() -> None:
    converter = _load_converter()
    state = {
        "state_dict": {
            "model.class_embed.weight": FakeTensor(2, 4),
            "model.class_embed.bias": FakeTensor(2),
            **{f"other.value_{index}": FakeTensor(1) for index in range(3)},
        }
    }

    with pytest.raises(converter.CheckpointConversionError, match="Too few"):
        converter._extract_model_state(state, FakeTorch(state))


def test_rejects_normalized_key_collision() -> None:
    converter = _load_converter()
    state = {
        "state_dict": {
            "model.class_embed.weight": FakeTensor(2, 4),
            "model._orig_mod.class_embed.weight": FakeTensor(2, 4),
            "model.class_embed.bias": FakeTensor(2),
        }
    }

    with pytest.raises(converter.CheckpointConversionError, match="same model key"):
        converter._extract_model_state(state, FakeTorch(state))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"class_names": []}, "non-empty list"),
        (
            {
                "class_names": ["ball"],
                "train_config": {"class_names": ["player"]},
            },
            "exactly match",
        ),
        (
            {
                "class_names": ["ball"],
                "train_config": {"class_names": ["ball"]},
                "model_config": {"model_name": "RFDETRSmall", "num_classes": 2},
            },
            "num_classes",
        ),
    ],
)
def test_rejects_inconsistent_training_config(tmp_path, overrides, message) -> None:
    converter = _load_converter()
    path = _write_training_config(tmp_path, **overrides)

    with pytest.raises(converter.CheckpointConversionError, match=message):
        converter._load_training_config(path)


def test_atomic_save_cleans_temporary_file_after_failure(tmp_path) -> None:
    converter = _load_converter()

    class FailingTorch:
        @staticmethod
        def save(payload, handle) -> None:
            handle.write(b"partial")
            raise RuntimeError("save failed")

    destination = tmp_path / "candidate.pth"
    with pytest.raises(RuntimeError, match="save failed"):
        converter._atomic_torch_save(
            {"model": {}},
            destination,
            torch_module=FailingTorch(),
            overwrite=False,
        )

    assert not destination.exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("existing", [False, True])
def test_failed_postcheck_does_not_publish_or_replace_checkpoint(tmp_path, existing):
    converter = _load_converter()
    destination = tmp_path / "candidate.pth"
    if existing:
        destination.write_bytes(b"known-good")

    def failed_check(staged):
        assert staged.is_file()
        assert staged != destination
        raise converter.CheckpointConversionError("load check failed")

    with pytest.raises(converter.CheckpointConversionError, match="load check failed"):
        converter._atomic_torch_save(
            {"model": {}}, destination, torch_module=FakeTorch({}),
            overwrite=existing, postcheck=failed_check,
        )
    assert destination.read_bytes() == b"known-good" if existing else not destination.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_mismatched_detection_head_is_rejected_before_publication(tmp_path, monkeypatch):
    converter = _load_converter()
    source = tmp_path / "candidate.ckpt"
    source.write_bytes(b"checkpoint")
    _write_training_config(tmp_path)
    checkpoint = _checkpoint()
    checkpoint["state_dict"]["model.class_embed.weight"] = FakeTensor(91, 4)
    checkpoint["state_dict"]["model.class_embed.bias"] = FakeTensor(91)
    monkeypatch.setattr(converter, "_import_torch", lambda: FakeTorch(checkpoint))
    with pytest.raises(converter.CheckpointConversionError, match="Detection-head dimensions"):
        converter.convert_checkpoint(source)
    assert not source.with_suffix(".pth").exists()


def test_postcheck_uses_safe_cpu_loader_and_validates_bidirectional_coverage(
    tmp_path, monkeypatch
) -> None:
    converter = _load_converter()
    checkpoint = tmp_path / "converted.pth"
    checkpoint.write_bytes(b"payload")
    calls = []

    class Inner:
        @staticmethod
        def state_dict():
            return {
                "backbone.weight": FakeTensor(4, 4),
                "class_embed.weight": FakeTensor(2, 4),
                "class_embed.bias": FakeTensor(2),
            }

    class Wrapper:
        model = Inner()

    class RFDETRSmall:
        def __init__(self) -> None:
            self.model = Wrapper()
            self.class_names = ["ball"]

    class RFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            calls.append((path, kwargs))
            return RFDETRSmall()

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETR=RFDETR))

    result = converter._postcheck_deployable_checkpoint(
        checkpoint,
        expected_shapes={
            "backbone.weight": (4, 4),
            "class_embed.weight": (2, 4),
            "class_embed.bias": (2,),
        },
        expected_model_name="RFDETRSmall",
        expected_class_names=["ball"],
    )

    assert calls == [
        (
            str(checkpoint),
            {"trust_checkpoint": False, "device": "cpu"},
        )
    ]
    assert result == {
        "status": "passed",
        "constructed_model": "RFDETRSmall",
        "source_key_coverage": 1.0,
        "target_key_coverage": 1.0,
    }
