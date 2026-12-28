"""Strict replay of an immutable completed native-window observation pass.

This is not model inference. The caller must verify source/model/cache hashes
and equality of the planned native windows before using this replay adapter.
"""

from math import isfinite

from football_vision.common.schemas import BoundingBox, Detection


class RecordedNativeDetail:
    def __init__(self, requests, *, fps):
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Positive finite source FPS required")
        self.fps = fps
        self.windows = {}
        self.called = set()
        for request in requests:
            index = request["frame_index"]
            if type(index) is not int or index < 0:
                raise ValueError("Invalid source frame")
            for view in request["views"]:
                width, height = view["extent"]
                key = (index, width, height)
                if key in self.windows or width <= 0 or height <= 0:
                    raise ValueError("Ambiguous or invalid replay window")
                self.windows[key] = view

    def detect(self, frame, *, frame_index, timestamp_seconds):
        key = (frame_index, frame.shape[1], frame.shape[0])
        if key not in self.windows or key in self.called:
            raise ValueError("Unplanned or repeated native replay request")
        if not isfinite(timestamp_seconds) or abs(timestamp_seconds - frame_index / self.fps) > 1e-9:
            raise ValueError("Replay source timestamp differs")
        self.called.add(key)
        view = self.windows[key]
        left, top = view["origin"]
        result = []
        for ordinal, row in enumerate(view["proposals"]):
            if row["image_id"] != frame_index:
                raise ValueError("Replay observation uses another source frame")
            x, y, w, h = row["bbox"]
            box = BoundingBox(x - left, y - top, x + w - left, y + h - top)
            if box.x1 < -1e-6 or box.y1 < -1e-6 or box.x2 > key[1] + 1e-6 or box.y2 > key[2] + 1e-6:
                raise ValueError("Replay observation lies outside its native window")
            result.append(Detection(f"recorded-native-{frame_index}-{ordinal}", frame_index,
                timestamp_seconds, "ball", row["score"], box, source_class_id=0, role="ball"))
        return result

    def verify_complete(self):
        if self.called != set(self.windows):
            raise ValueError("Native replay did not consume exactly the frozen requests")
