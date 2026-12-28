"""Opt-in native-detail TRAIN transforms with full-box preservation and audit.

This is derived augmentation, not new independent labelled data. Validation and
test transforms, dataset length, parent weights and saved labels are untouched.
"""

import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


class NativeContextTransform:
    def __init__(self, original, spec, *, seed, audit_path=None):
        allowed = {"probability", "sizes", "jitter_fraction"}
        if set(spec) != allowed:
            raise ValueError("Native context policy requires exactly probability, sizes and jitter_fraction")
        self.probability, self.sizes, self.jitter = spec["probability"], spec["sizes"], spec["jitter_fraction"]
        if (type(self.probability) not in (int, float) or not math.isfinite(self.probability)
                or not 0 <= self.probability <= 1 or type(self.jitter) not in (int, float)
                or not math.isfinite(self.jitter) or not 0 <= self.jitter <= .3
                or not isinstance(self.sizes, list) or not self.sizes
                or any(type(size) is not int or size < 96 for size in self.sizes)):
            raise ValueError("Invalid bounded native context policy")
        self.original = original
        self.rng = random.Random(seed)
        self.audit_path = Path(audit_path) if audit_path else None
        self.draw = 0

    def __call__(self, image, target):
        import torch
        from PIL import Image

        if not isinstance(image, Image.Image) or not isinstance(target, dict):
            raise TypeError("Native context crop must precede pixel resizing/tensor normalization")
        width, height = image.size
        boxes = target["boxes"]
        if (not isinstance(boxes, torch.Tensor) or boxes.ndim != 2 or boxes.shape[1] != 4
                or not torch.isfinite(boxes).all() or target["size"].tolist() != [height, width]
                or any(key in target for key in ("masks", "keypoints"))):
            raise ValueError("Unsupported native prepared box targets")
        row = {"draw": self.draw, "image_id": int(target["image_id"].item()),
            "source_size": [width, height], "crop_xywh": None}
        self.draw += 1
        if len(boxes) and self.rng.random() < self.probability:
            if (torch.any(boxes[:, :2] < 0) or torch.any(boxes[:, 2:] > torch.tensor([width, height]))
                    or torch.any(boxes[:, 2:] <= boxes[:, :2])):
                raise ValueError("Invalid native positive box geometry")
            size = self.rng.choice(self.sizes)
            cw, ch = min(size, width), min(size, height)
            xmin, ymin = boxes[:, :2].min(0).values.tolist()
            xmax, ymax = boxes[:, 2:].max(0).values.tolist()
            low_x, high_x = max(0, math.ceil(xmax - cw)), min(width - cw, math.floor(xmin))
            low_y, high_y = max(0, math.ceil(ymax - ch)), min(height - ch, math.floor(ymin))
            if low_x <= high_x and low_y <= high_y and (cw < width or ch < height):
                left = min(high_x, max(low_x, round((xmin + xmax) / 2 - cw / 2 + self.rng.uniform(-self.jitter, self.jitter) * cw)))
                top = min(high_y, max(low_y, round((ymin + ymax) / 2 - ch / 2 + self.rng.uniform(-self.jitter, self.jitter) * ch)))
                translated = boxes.clone() - torch.tensor([left, top, left, top], dtype=boxes.dtype)
                target = dict(target, boxes=translated, size=torch.tensor([ch, cw]))
                image = image.crop((left, top, left + cw, top + ch))
                row["crop_xywh"] = [left, top, cw, ch]
                row["translated_boxes_xyxy"] = translated.tolist()
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        return self.original(image, target) if self.original else (image, target)


@contextmanager
def native_context_training(config, *, output_dir):
    spec = config.get("native_context_crops")
    if spec is None:
        yield
        return
    if config.get("task") != "ball" or config.get("num_workers", 0) != 0:
        raise ValueError("Audited native context augmentation requires ball-only training and zero loader workers")
    # Validate before model training, including when a library hook changes.
    NativeContextTransform(None, spec, seed=config["seed"])
    from rfdetr.training.module_data import RFDETRDataModule

    original = RFDETRDataModule.train_dataloader
    installed = []
    audit_path = Path(output_dir) / "native-context-draws.jsonl"
    if audit_path.exists():
        raise ValueError("Native context draw audit must be new")

    def loader(module):
        base = original(module)
        raw = getattr(base.dataset, "_dataset", base.dataset)
        if (raw is getattr(module, "_dataset_val", None) or raw is getattr(module, "_dataset_test", None)
                or not hasattr(raw, "_transforms")):
            raise ValueError("Cannot establish a separate native training transform")
        if not any(dataset is raw for dataset, _ in installed):
            previous = raw._transforms
            raw._transforms = NativeContextTransform(previous, spec, seed=config["seed"] + 701, audit_path=audit_path)
            installed.append((raw, previous))
        return base

    try:
        with patch.object(RFDETRDataModule, "train_dataloader", loader):
            yield
    finally:
        for dataset, previous in installed:
            dataset._transforms = previous
