import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from football_vision.training.native_context import NativeContextTransform, native_context_training

SPEC = {"probability": 1., "sizes": [320, 640], "jitter_fraction": .2}


def sample():
    image = Image.fromarray(np.arange(900 * 1200 * 3, dtype=np.uint8).reshape(900, 1200, 3))
    target = {"boxes": torch.tensor([[595., 445., 605., 455.]]), "labels": torch.tensor([0]),
        "image_id": torch.tensor([7]), "area": torch.tensor([100.]), "size": torch.tensor([900, 1200]),
        "orig_size": torch.tensor([900, 1200])}
    return image, target


def test_exact_native_pixels_and_whole_box_translation_without_input_mutation(tmp_path):
    image, target = sample()
    before = deepcopy(target)
    audit = tmp_path / "draws.jsonl"
    transform = NativeContextTransform(None, SPEC, seed=42, audit_path=audit)
    cropped, converted = transform(image, target)
    row = json.loads(audit.read_text())
    x, y, w, h = row["crop_xywh"]
    assert np.array_equal(np.asarray(cropped), np.asarray(image)[y:y + h, x:x + w])
    assert torch.equal(converted["boxes"], target["boxes"] - torch.tensor([x, y, x, y]))
    assert all(torch.equal(target[k], before[k]) for k in target)
    assert converted["boxes"].min() >= 0 and converted["boxes"][:, 2].max() <= w
    assert torch.equal(converted["area"], before["area"])


def test_all_boxes_retained_or_skip_instead_of_cropping_off_targets():
    image, target = sample()
    target["boxes"] = torch.tensor([[10., 10., 20., 20.], [1000., 800., 1010., 810.]])
    cropped, converted = NativeContextTransform(None, SPEC, seed=42)(image, target)
    assert cropped is image and converted is target


def test_no_new_negative_crops_from_empty_full_frame():
    image, target = sample()
    target["boxes"] = torch.empty((0, 4))
    assert NativeContextTransform(None, SPEC, seed=42)(image, target) == (image, target)


def test_repeatable_separate_rng_and_downstream_transform_runs():
    a, b = (NativeContextTransform(None, SPEC, seed=42) for _ in range(2))
    for _ in range(10):
        image, target = sample()
        i, t = a(image, target)
        j, u = b(image, target)
        assert np.array_equal(i, j) and torch.equal(t["boxes"], u["boxes"])
    called = []
    transform = NativeContextTransform(lambda image, target: (called.append(image.size) or image, target), SPEC, seed=42)
    transform(*sample())
    assert called


@pytest.mark.parametrize("bad", [{**SPEC, "probability": 2}, {**SPEC, "sizes": [1]}, {**SPEC, "jitter_fraction": .9}, {**SPEC, "unknown": True}])
def test_invalid_policy_rejected(bad):
    with pytest.raises(ValueError):
        NativeContextTransform(None, bad, seed=42)


def test_validation_transform_untouched_and_training_transform_restored(monkeypatch, tmp_path):
    from rfdetr.training.module_data import RFDETRDataModule

    original = lambda image, target: (image, target)
    train, valid = SimpleNamespace(_transforms=original), SimpleNamespace(_transforms=original)
    module = SimpleNamespace(_dataset_val=valid, _dataset_test=None)
    monkeypatch.setattr(RFDETRDataModule, "train_dataloader", lambda module: SimpleNamespace(dataset=train))
    config = {"task": "ball", "seed": 42, "num_workers": 0, "native_context_crops": SPEC}
    with native_context_training(config, output_dir=tmp_path):
        RFDETRDataModule.train_dataloader(module)
        assert isinstance(train._transforms, NativeContextTransform) and valid._transforms is original
        first = train._transforms
        RFDETRDataModule.train_dataloader(module)
        assert train._transforms is first
    assert train._transforms is original and valid._transforms is original


def test_validation_alias_and_worker_mode_fail_closed(monkeypatch, tmp_path):
    from rfdetr.training.module_data import RFDETRDataModule

    config = {"task": "ball", "seed": 42, "num_workers": 0, "native_context_crops": SPEC}
    dataset = SimpleNamespace(_transforms=None)
    monkeypatch.setattr(RFDETRDataModule, "train_dataloader", lambda module: SimpleNamespace(dataset=dataset))
    with native_context_training(config, output_dir=tmp_path), pytest.raises(ValueError):
        RFDETRDataModule.train_dataloader(SimpleNamespace(_dataset_val=dataset))
    with pytest.raises(ValueError), native_context_training(dict(config, num_workers=1), output_dir=tmp_path):
        pass
