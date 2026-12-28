"""Opt-in RF-DETR adapter retaining the configured inclusive score cutoff.

RF-DETR 1.9.4 filters ``scores > threshold`` before returning measurements.
With float16 scores, the scalar itself can round up to an eligible score bin.
Retrieve one half-precision bin below the desired cutoff and let the unchanged
base adapter apply its original float-valued class cutoff. Scores are never raised.
"""

import numpy as np

from football_vision.detection.rfdetr import RFDETRDetector


def retrieval_floor(threshold):
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Expected a finite detection threshold between zero and one")
    return max(0.0, float(np.nextafter(np.float16(threshold), np.float16(-np.inf))))


class _PredictionFloorGuard:
    def __init__(self, model):
        self.model = model

    def predict(self, image, *, threshold):
        return self.model.predict(image, threshold=retrieval_floor(threshold))


class ThresholdSafeRFDETRDetector(RFDETRDetector):
    """Experimental only; all final class thresholds and measurements stay intact."""

    def __init__(self, config):
        super().__init__(config)
        self._model = _PredictionFloorGuard(self._model)
