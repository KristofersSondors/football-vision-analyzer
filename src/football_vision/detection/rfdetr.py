from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import DetectorConfig
from football_vision.common.schemas import BoundingBox, Detection


class RFDETRDetector:
    """Lazy RF-DETR adapter; model weights are loaded only when analysis starts."""

    def __init__(self, config: DetectorConfig) -> None:
        try:
            import torch
            from rfdetr import RFDETR, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
        except ImportError as exc:
            raise RuntimeError(
                "RF-DETR is not installed. Install the optional detector dependency with "
                "`python -m pip install -e .[detector-rfdetr]`, or use configs/demo.json."
            ) from exc

        models: dict[str, Callable[..., object]] = {
            "nano": RFDETRNano,
            "small": RFDETRSmall,
            "medium": RFDETRMedium,
            "large": RFDETRLarge,
        }
        self._config = config
        if not config.class_map:
            raise ValueError("RF-DETR requires at least one mapped class")
        model_options = (
            {"resolution": config.inference_resolution}
            if config.inference_resolution is not None
            else {}
        )
        if config.checkpoint_path is not None:
            checkpoint = Path(config.checkpoint_path).expanduser().resolve()
            if not checkpoint.is_file():
                raise RuntimeError(f"RF-DETR checkpoint does not exist: {checkpoint}")
            self._model = RFDETR.from_checkpoint(str(checkpoint), **model_options)
            actual_class_names = list(self._model.class_names)
            if actual_class_names != config.expected_class_names:
                raise RuntimeError(
                    "RF-DETR checkpoint classes do not match the configured expectation: "
                    f"expected {config.expected_class_names}, got {actual_class_names}"
                )
            invalid_ids = sorted(
                class_id
                for class_id in config.class_map
                if class_id < 0 or class_id >= len(actual_class_names)
            )
            if invalid_ids:
                raise RuntimeError(
                    "Custom RF-DETR checkpoints use zero-based class IDs; "
                    f"class_map contains IDs outside the checkpoint classes: {invalid_ids}"
                )
        else:
            self._model = models[config.model_size](**model_options)
        if torch.cuda.is_available():
            self._model.inference(dtype=torch.float16)

    @property
    def name(self) -> str:
        if self._config.checkpoint_path is not None:
            return f"rf-detr-checkpoint-{Path(self._config.checkpoint_path).stem}"
        return f"rf-detr-{self._config.model_size}"

    def detect(
        self, frame: np.ndarray, *, frame_index: int, timestamp_seconds: float
    ) -> list[Detection]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = self._predict_detections(
            rgb_frame,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
        )

        tiled_class_ids = set(self._config.tiled_class_ids)
        if not tiled_class_ids:
            return detections
        fallback_threshold = self._config.tiled_fallback_threshold
        if fallback_threshold is not None and detections:
            # The full-frame observation has priority. Searching more tiles here
            # adds latency and introduces competing boot/line/spare-ball boxes.
            return [max(detections, key=lambda item: item.confidence)]

        tiled_detections: list[Detection] = []
        for tile_index, (x1, y1, x2, y2) in enumerate(
            _tile_bounds(
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
                rows=self._config.tile_rows,
                columns=self._config.tile_columns,
                overlap_ratio=self._config.tile_overlap_ratio,
            )
        ):
            tiled_detections.extend(
                self._predict_detections(
                    rgb_frame[y1:y2, x1:x2],
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    detection_id_prefix=f"tile{tile_index:02d}",
                    allowed_class_ids=tiled_class_ids,
                    x_offset=x1,
                    y_offset=y1,
                    confidence_override=fallback_threshold,
                )
            )
        if fallback_threshold is not None:
            return (
                [max(tiled_detections, key=lambda item: item.confidence)]
                if tiled_detections
                else []
            )
        detections.extend(tiled_detections)
        return detections

    def _predict_detections(
        self,
        rgb_image: np.ndarray,
        *,
        frame_width: int,
        frame_height: int,
        frame_index: int,
        timestamp_seconds: float,
        detection_id_prefix: str | None = None,
        allowed_class_ids: set[int] | None = None,
        x_offset: int = 0,
        y_offset: int = 0,
        confidence_override: float | None = None,
    ) -> list[Detection]:
        threshold_class_ids = allowed_class_ids or set(self._config.class_map)
        inference_threshold = (
            confidence_override
            if confidence_override is not None
            else min(
                self._config.class_thresholds.get(class_id, self._config.threshold)
                for class_id in threshold_class_ids
            )
        )
        predictions = self._model.predict(rgb_image, threshold=inference_threshold)
        detections: list[Detection] = []
        for index, (xyxy, confidence, class_id) in enumerate(
            zip(predictions.xyxy, predictions.confidence, predictions.class_id, strict=True)
        ):
            source_class_id = int(class_id)
            if allowed_class_ids is not None and source_class_id not in allowed_class_ids:
                continue
            label = self._config.class_map.get(source_class_id)
            if label is None:
                continue
            class_threshold = (
                confidence_override
                if confidence_override is not None
                else self._config.class_thresholds.get(source_class_id, self._config.threshold)
            )
            if float(confidence) < class_threshold:
                continue
            tile_x1, tile_y1, tile_x2, tile_y2 = (float(value) for value in xyxy)
            if not all(
                isfinite(value)
                for value in (tile_x1, tile_y1, tile_x2, tile_y2, float(confidence))
            ):
                continue
            # Predictions are local to the observed image. Intersect before applying
            # tile offsets; otherwise unseen pixels beyond a tile become detections.
            tile_x1 = max(0.0, tile_x1)
            tile_y1 = max(0.0, tile_y1)
            tile_x2 = min(float(rgb_image.shape[1]), tile_x2)
            tile_y2 = min(float(rgb_image.shape[0]), tile_y2)
            if tile_x2 <= tile_x1 or tile_y2 <= tile_y1:
                continue
            box = BoundingBox(
                tile_x1 + x_offset,
                tile_y1 + y_offset,
                tile_x2 + x_offset,
                tile_y2 + y_offset,
            ).clipped(
                frame_width=frame_width, frame_height=frame_height
            )
            detections.append(
                Detection(
                    detection_id=(
                        f"f{frame_index:08d}-{detection_id_prefix}-d{index:03d}"
                        if detection_id_prefix is not None
                        else f"f{frame_index:08d}-d{index:03d}"
                    ),
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    label=label,
                    confidence=float(confidence),
                    bbox=box,
                    source_class_id=source_class_id,
                    role="ball" if label == "ball" else "player",
                )
            )
        return detections


def _tile_bounds(
    *,
    frame_width: int,
    frame_height: int,
    rows: int,
    columns: int,
    overlap_ratio: float,
) -> list[tuple[int, int, int, int]]:
    """Return row-major tiles whose adjacent overlap is relative to the full frame."""

    if rows > frame_height or columns > frame_width:
        raise ValueError("Tile grid cannot have more rows or columns than image pixels")
    horizontal_padding = round(frame_width * overlap_ratio / 2.0)
    vertical_padding = round(frame_height * overlap_ratio / 2.0)
    bounds: list[tuple[int, int, int, int]] = []
    for row in range(rows):
        base_y1 = frame_height * row // rows
        base_y2 = frame_height * (row + 1) // rows
        y1 = max(0, base_y1 - (vertical_padding if row > 0 else 0))
        y2 = min(
            frame_height,
            base_y2 + (vertical_padding if row < rows - 1 else 0),
        )
        for column in range(columns):
            base_x1 = frame_width * column // columns
            base_x2 = frame_width * (column + 1) // columns
            x1 = max(0, base_x1 - (horizontal_padding if column > 0 else 0))
            x2 = min(
                frame_width,
                base_x2 + (horizontal_padding if column < columns - 1 else 0),
            )
            bounds.append((x1, y1, x2, y2))
    return bounds
