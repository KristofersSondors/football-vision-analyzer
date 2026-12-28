from __future__ import annotations

from typing import Protocol

from football_vision.common.schemas import Detection


class Tracker(Protocol):
    @property
    def name(self) -> str: ...

    def update(
        self, detections: list[Detection], *, timestamp_seconds: float
    ) -> list[Detection]: ...

