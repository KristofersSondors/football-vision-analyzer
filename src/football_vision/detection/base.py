from __future__ import annotations

from typing import Protocol

import numpy as np

from football_vision.common.schemas import Detection


class Detector(Protocol):
    """Model-independent detection contract."""

    @property
    def name(self) -> str: ...

    def detect(
        self, frame: np.ndarray, *, frame_index: int, timestamp_seconds: float
    ) -> list[Detection]: ...

