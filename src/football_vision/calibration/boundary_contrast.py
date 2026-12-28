"""Opt-in research guard against internal markings becoming outer boundaries."""

import cv2
import numpy as np

from football_vision.calibration.field_region import DynamicPitchRegionFilter


def observed_line_turf_contrast(hsv, turf, line):
    """Sample both sides of actual painted support, not an extrapolated triangle.

    A center-circle arc can split a frame into a triangle containing spectators,
    even though the local marking has turf on both sides. Global outside-turf
    fraction alone therefore does not establish an outer touchline.
    """
    slope, intercept = line
    _, saturation, value = cv2.split(hsv)
    height, width = turf.shape
    white = (saturation <= 105) & (value >= 135)
    tolerance = max(2, round(height / 270))
    xs = []
    for x in np.linspace(0, width - 1, min(width, 256)):
        px, py = round(x), round(slope * x + intercept)
        lo, hi = max(0, py - tolerance), min(height, py + tolerance + 1)
        if lo < hi and np.any(white[lo:hi, px]):
            xs.append(px)
    # Look beyond the narrow grass apron outside a genuine painted boundary.
    # Immediate green on both sides alone must NOT disable that true touchline.
    offsets = [max(3, round(height * fraction)) for fraction in (.03, .06, .10)]
    above, below = [], []
    supported_columns = 0
    for x in xs:
        y = slope * x + intercept
        column_above, column_below = [], []
        for offset in offsets:
            up, down = round(y - offset), round(y + offset)
            if 0 <= up < height and 0 <= down < height:
                column_above.append(bool(turf[up, x]))
                column_below.append(bool(turf[down, x]))
        # Do not let unrelated white adverts/spectators on the extrapolated
        # line dilute the evidence at the actual marking inside the pitch.
        if len(column_below) >= 2 and np.mean(column_below) >= .8:
            supported_columns += 1
            above.extend(column_above)
            below.extend(column_below)
    return {"painted_columns": len(xs), "field_supported_columns": supported_columns,
        "above_turf": float(np.mean(above)) if above else None,
        "below_turf": float(np.mean(below)) if below else None}


class ContrastGuardPitchFilter(DynamicPitchRegionFilter):
    """Research-only: preserve true outer evidence, abstain on internal markings.

    This changes only far-boundary hypotheses. The actual turf hull and separate
    near-touchline exclusion remain in force. It never declares all detections
    on-field merely because a line is rejected. Default pipeline is unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contrast_rejections = 0
        self.contrast_diagnostic = None

    def _detect_far_touchline(self, hsv, raw_turf, component):
        line, span, support = super()._detect_far_touchline(hsv, raw_turf, component)
        self.contrast_diagnostic = None
        if line is None:
            return line, span, support
        contrast = observed_line_turf_contrast(hsv, raw_turf, line)
        self.contrast_diagnostic = contrast
        has_support = contrast["field_supported_columns"] >= 16 and contrast["above_turf"] is not None
        interior = has_support and contrast["above_turf"] >= .85 and contrast["below_turf"] >= .85
        if not has_support or interior:
            self.contrast_rejections += 1
            self.contrast_diagnostic = dict(contrast, rejection="interior_turf_both_sides" if interior else "unsupported_extrapolated_line")
            return None, 0., 0.
        return line, span, support

    def diagnostics(self):
        result = super().diagnostics()
        result["research_boundary_contrast"] = {"rejected_far_lines": self.contrast_rejections,
            "last_contrast": self.contrast_diagnostic, "default_pipeline_changed": False}
        return result
