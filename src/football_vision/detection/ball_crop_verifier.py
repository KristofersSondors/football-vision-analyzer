"""Optional research-only ball-crop verifier with checksum-bound local weights."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from football_vision.training.integrity import sha256_file


def extract_ball_crop(frame, box):
    x, y, w, h = box
    if frame.size == 0 or w <= 0 or h <= 0 or not np.isfinite(box).all():
        raise ValueError("Nonempty image and finite positive box required")
    side = min(max(32, int(max(w, h) * 3)), frame.shape[0], frame.shape[1])
    x0 = max(0, min(frame.shape[1] - side, int(x + w / 2 - side / 2)))
    y0 = max(0, min(frame.shape[0] - side, int(y + h / 2 - side / 2)))
    return cv2.resize(frame[y0 : y0 + side, x0 : x0 + side], (96, 96))


class BallCropVerifier:
    """Sigmoid scores are uncalibrated evidence, NOT replacement detector confidence.

    This class only scores crops. Use the separately tested confuser guard to
    combine scores with actual full-frame/person observations. Research licence
    restrictions follow the training data; never enable silently in a product.
    """

    def __init__(
        self,
        head_path,
        backbone_path,
        *,
        expected_head_sha256,
        expected_backbone_sha256,
        device=None,
    ):
        head_path, backbone_path = Path(head_path), Path(backbone_path)
        if (
            sha256_file(head_path) != expected_head_sha256
            or sha256_file(backbone_path) != expected_backbone_sha256
        ):
            raise ValueError("Verifier artifact checksum mismatch")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = resnet18(weights=None)
        self.model.load_state_dict(torch.load(backbone_path, map_location="cpu", weights_only=True))
        self.model.fc = nn.Identity()
        self.model.eval().to(self.device)
        self.state = torch.load(head_path, map_location="cpu", weights_only=True)
        expected = {"weight": (1, 512), "bias": (1,), "mean": (512,), "std": (512,)}
        if set(self.state) != set(expected) or any(
            tuple(self.state[k].shape) != v or not torch.isfinite(self.state[k]).all()
            for k, v in expected.items()
        ):
            raise ValueError("Invalid linear-head tensors")
        if not (self.state["std"] > 0).all():
            raise ValueError("Invalid feature normalization")

    def score_boxes(self, frame, boxes):
        if not boxes:
            return []
        crops = [extract_ball_crop(frame, box) for box in boxes]
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        results = []
        with torch.inference_mode():
            for i in range(0, len(crops), 64):
                batch = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in crops[i : i + 64]])
                x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device).float() / 255
                features = self.model((x - mean) / std).cpu()
                features = (features - self.state["mean"]) / self.state["std"]
                results.extend(
                    torch.sigmoid(features @ self.state["weight"].T + self.state["bias"])
                    .flatten()
                    .tolist()
                )
        return results
