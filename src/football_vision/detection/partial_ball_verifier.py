"""Research-only tight/context ball evidence; never creates a detector proposal."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from football_vision.detection.ball_crop_verifier import extract_ball_crop
from football_vision.training.integrity import sha256_file


def extract_tight_crop(frame, box):
    if len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0 or frame.size == 0:
        raise ValueError("Nonempty frame and finite positive box required")
    x, y, w, h = box
    side = min(max(16, int(max(w, h) * 1.25)), *frame.shape[:2])
    left = max(0, min(frame.shape[1] - side, int(x + w / 2 - side / 2)))
    top = max(0, min(frame.shape[0] - side, int(y + h / 2 - side / 2)))
    return cv2.resize(frame[top:top + side, left:left + side], (96, 96))


def crop_pair(frame, box):
    return np.stack((extract_tight_crop(frame, box), extract_ball_crop(frame, box)))


class PartialBallFeatures:
    def __init__(self, backbone_path, *, expected_sha256, device="cpu"):
        if sha256_file(Path(backbone_path)) != expected_sha256:
            raise ValueError("Backbone checksum mismatch")
        self.device = device
        self.model = resnet18(weights=None)
        self.model.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
        self.model.fc = nn.Identity()
        self.model.eval().to(device)

    def encode(self, pairs):
        if len(pairs) == 0:
            return torch.empty((0, 1024))
        result = []
        mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]
        with torch.inference_mode():
            for start in range(0, len(pairs), 24):
                batch = np.asarray(pairs[start:start + 24])
                if batch.shape[1:] != (2, 96, 96, 3):
                    raise ValueError("Expected native-derived tight/context crop pairs")
                rgb = batch.reshape(-1, 96, 96, 3)[..., ::-1].copy()
                pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().to(self.device) / 255
                result.append(self.model((pixels - mean) / std).reshape(-1, 1024).cpu())
        return torch.cat(result).clone()


def score_partial_features(state, features):
    dimensions = state["weight"].shape[1]
    x = features if dimensions == 1024 else features[:, 512:]
    if x.shape[1] != dimensions:
        raise ValueError("Head feature geometry differs")
    return torch.sigmoid(((x - state["mean"]) / state["std"]) @ state["weight"].T + state["bias"]).flatten().tolist()


class PartialBallCropVerifier:
    """Uncalibrated evidence at fixed .50; not a ball detector or active-ball ID."""

    def __init__(self, head_path, backbone_path, *, expected_head_sha256,
                 expected_backbone_sha256, device="cpu"):
        if sha256_file(Path(head_path)) != expected_head_sha256:
            raise ValueError("Partial verifier head checksum mismatch")
        self.state = torch.load(head_path, map_location="cpu", weights_only=True)
        expected = {"weight": (1, 1024), "bias": (1,), "mean": (1024,), "std": (1024,)}
        if set(self.state) != set(expected) or any(
            tuple(self.state[key].shape) != shape or not torch.isfinite(self.state[key]).all()
            for key, shape in expected.items()
        ) or not (self.state["std"] > 0).all():
            raise ValueError("Invalid partial verifier tensors")
        self.features = PartialBallFeatures(backbone_path, expected_sha256=expected_backbone_sha256, device=device)

    def score_boxes(self, frame, boxes):
        if not boxes:
            return []
        return score_partial_features(self.state, self.features.encode([crop_pair(frame, box) for box in boxes]))
