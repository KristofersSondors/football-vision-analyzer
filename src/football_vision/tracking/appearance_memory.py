"""Optional pose/view-aware descriptor memory; similarity is NOT a probability."""

import math
from collections import deque

import numpy as np


class AppearanceMemory:
    """Retain spaced, explicitly clean observations instead of one averaged descriptor.

    No person identification across matches, no synthetic descriptors and no
    claim that a supplied track ID is ground truth. Call reset at every cut.
    """

    def __init__(self, *, capacity=32, top_k=3, minimum_spacing_seconds=0.5):
        if type(capacity) is not int or type(top_k) is not int or not 1 <= top_k <= capacity:
            raise ValueError("Memory requires integer 1 <= top_k <= capacity")
        if not math.isfinite(minimum_spacing_seconds) or minimum_spacing_seconds < 0:
            raise ValueError("Memory spacing must be finite and nonnegative")
        self.capacity, self.top_k, self.spacing = capacity, top_k, minimum_spacing_seconds
        self._data = {}
        self._dimension = None

    def reset(self):
        self._data.clear()
        self._dimension = None

    def add(self, identity, feature, *, timestamp_seconds, clean):
        if type(identity) is not int or identity < 0 or type(clean) is not bool:
            raise ValueError("Require a nonnegative integer track ID and explicit clean flag")
        if not math.isfinite(timestamp_seconds) or timestamp_seconds < 0:
            raise ValueError("Invalid source timestamp")
        if not clean:
            return False
        value = np.asarray(feature, dtype=float)
        if value.ndim != 1 or not value.size or not np.isfinite(value).all():
            raise ValueError("Require a finite feature vector")
        norm = np.linalg.norm(value)
        if norm < 1e-12:
            raise ValueError("Zero descriptors cannot establish appearance evidence")
        if self._dimension is not None and len(value) != self._dimension:
            raise ValueError("Descriptor dimensions differ")
        self._dimension = len(value)
        if identity in self._data:
            last = self._data[identity][-1][0]
            if timestamp_seconds <= last:
                raise ValueError("Per-track source time must increase")
            if timestamp_seconds - last < self.spacing - 1e-9:
                return False
        bank = self._data.setdefault(identity, deque(maxlen=self.capacity))
        bank.append((timestamp_seconds, (value / norm).copy()))
        return True

    def sample_count(self, identity):
        return len(self._data.get(identity, ()))

    def retain(self, identities):
        """Discard removed identities so long videos cannot grow memory without bound."""
        self._data = {i: bank for i, bank in self._data.items() if i in identities}

    def similarities(self, query, *, mode="topk"):
        if mode not in {"topk", "centroid"}:
            raise ValueError("Memory mode must be topk or centroid")
        values = np.asarray(query, dtype=float)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Queries must be a finite 2D descriptor array")
        identities = sorted(self._data)
        if not identities:
            return identities, np.empty((len(values), 0))
        if values.shape[1] != self._dimension:
            raise ValueError("Query descriptor dimension mismatch")
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        if (norm < 1e-12).any():
            raise ValueError("Zero query descriptor")
        values = values / norm
        scores = []
        for identity in identities:
            gallery = np.asarray([v for _, v in self._data[identity]])
            if mode == "centroid":
                center = gallery.mean(0)
                center /= max(np.linalg.norm(center), 1e-12)
                scores.append(values @ center)
                continue
            similarity = values @ gallery.T
            k = min(self.top_k, len(gallery))
            scores.append(np.sort(similarity, axis=1)[:, -k:].mean(1))
        return identities, np.clip(np.column_stack(scores), -1, 1)
