"""Optional threshold-aware partial assignment; no tracker-library monkey patches."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def thresholded_assignment(
    similarities: np.ndarray,
    minimum_similarity: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Maximize valid similarity while permitting tracks/detections to stay unmatched.

    Invalid edges are masked *before* solving. One zero-benefit dummy per track
    makes unmatched assignment possible in rectangular and square matrices. This
    is maximum-similarity partial matching, NOT maximum-cardinality matching.
    """
    scores = np.asarray(similarities, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Association scores must be a finite two-dimensional matrix")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Association similarities must be within [0, 1]")
    if not math.isfinite(minimum_similarity) or not 0 <= minimum_similarity <= 1:
        raise ValueError("Minimum similarity must be finite and within [0, 1]")
    n, m = scores.shape
    matched = []
    if n and m:
        augmented = np.zeros((n, m + n), dtype=float)
        augmented[:, :m] = np.where(scores >= minimum_similarity, scores, -1.0)
        rows, cols = linear_sum_assignment(augmented, maximize=True)
        matched = [
            (int(r), int(c))
            for r, c in zip(rows, cols, strict=True)
            if c < m and scores[r, c] >= minimum_similarity
        ]
    used_rows = {r for r, _ in matched}
    used_cols = {c for _, c in matched}
    return (
        matched,
        [i for i in range(n) if i not in used_rows],
        [j for j in range(m) if j not in used_cols],
    )


def recent_first_assignment(
    similarities: np.ndarray,
    minimum_similarity: float,
    recent_rows: list[bool],
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Same threshold, with currently observed tracks matched before lost tracks."""
    scores = np.asarray(similarities, dtype=float)
    thresholded_assignment(scores, minimum_similarity)  # Shared validation.
    if len(recent_rows) != scores.shape[0] or any(type(x) is not bool for x in recent_rows):
        raise ValueError("Recent-track mask must contain one Boolean per score row")
    remaining_cols = list(range(scores.shape[1]))
    result = []
    for recent in (True, False):
        selected_rows = [i for i, flag in enumerate(recent_rows) if flag is recent]
        part = scores[np.ix_(selected_rows, remaining_cols)]
        matches, _, unmatched_cols = thresholded_assignment(part, minimum_similarity)
        result.extend((selected_rows[i], remaining_cols[j]) for i, j in matches)
        remaining_cols = [remaining_cols[j] for j in unmatched_cols]
    used_rows = {i for i, _ in result}
    return sorted(result), [i for i in range(scores.shape[0]) if i not in used_rows], remaining_cols
