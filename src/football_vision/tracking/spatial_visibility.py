"""Conservative box-overlap hints, not pixel/anatomical visibility ground truth."""

import numpy as np


def rectangle_union_area(rectangles):
    rectangles = [r for r in rectangles if r[2] > r[0] and r[3] > r[1]]
    xs = sorted({x for r in rectangles for x in [r[0], r[2]]})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((r[1], r[3]) for r in rectangles if r[0] < right and r[2] > left)
        length, end = 0.0, -np.inf
        for start, stop in intervals:
            length += max(0.0, stop - max(start, end))
            end = max(end, stop)
        area += (right - left) * length
    return area


def clear_crop_bands(boxes_xyxy, *, image_size, regions=4, maximum_overlap=0.25):
    boxes = np.asarray(boxes_xyxy, float)
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not np.isfinite(boxes).all()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
        or type(regions) is not int
        or regions < 1
        or not np.isfinite(maximum_overlap)
        or not 0 <= maximum_overlap <= 1
        or len(image_size) != 2
        or min(image_size) <= 0
    ):
        raise ValueError("Provide valid source boxes, image dimensions and band settings")
    width, height = image_size
    clear = np.zeros((len(boxes), regions), bool)
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        for part in range(regions):
            top, bottom = y1 + (y2 - y1) * part / regions, y1 + (y2 - y1) * (part + 1) / regions
            bounds = (max(0.0, x1), max(0.0, top), min(width, x2), min(height, bottom))
            full_area = (x2 - x1) * (bottom - top)
            inside = max(0.0, bounds[2] - bounds[0]) * max(0.0, bounds[3] - bounds[1])
            overlaps = [
                (max(bounds[0], a), max(bounds[1], b), min(bounds[2], c), min(bounds[3], d))
                for other, (a, b, c, d) in enumerate(boxes)
                if other != index
            ]
            visible_fraction = (inside - rectangle_union_area(overlaps)) / full_area
            clear[index, part] = visible_fraction >= 1 - maximum_overlap - 1e-12
    return clear


def masked_similarity(
    query_global, query_parts, query_clear, reference_global, reference_parts, reference_clear
):
    """Pairwise cosine from mutually usable bands, global fallback if none exist."""
    qg, qp, qmask = np.asarray(query_global), np.asarray(query_parts), np.asarray(query_clear, bool)
    rg, rp, rmask = (
        np.asarray(reference_global),
        np.asarray(reference_parts),
        np.asarray(reference_clear, bool),
    )
    if (
        qg.ndim != 2
        or rg.ndim != 2
        or qp.ndim != 3
        or rp.ndim != 3
        or qp.shape[:2] != qmask.shape
        or rp.shape[:2] != rmask.shape
        or len(qp) != len(qg)
        or len(rp) != len(rg)
        or qp.shape[1:] != rp.shape[1:]
        or qg.shape[1] != rg.shape[1]
        or not all(np.isfinite(v).all() for v in [qg, qp, rg, rp])
    ):
        raise ValueError("Pairwise global/band descriptors and clear masks must align")

    def normalise(values):
        return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)

    global_cosine = normalise(qg) @ normalise(rg).T
    part_cosine = np.einsum("npd,kpd->nkp", normalise(qp), normalise(rp), optimize=True)
    mutually_clear = qmask[:, None, :] & rmask[None, :, :]
    counts = mutually_clear.sum(axis=2)
    local = (part_cosine * mutually_clear).sum(axis=2) / np.maximum(counts, 1)
    return np.where(counts > 0, 0.5 * global_cosine + 0.5 * local, global_cosine)


def region_prototypes(global_values, parts, clear, identities, frames, *, minimum_moments=3):
    identities, frames = np.asarray(identities), np.asarray(frames)
    global_values, parts, clear = (
        np.asarray(global_values),
        np.asarray(parts),
        np.asarray(clear, bool),
    )
    if (
        len(identities) != len(global_values)
        or identities.shape != frames.shape
        or parts.shape[:2] != clear.shape
        or len(parts) != len(identities)
    ):
        raise ValueError("Prototype source rows must align")
    keys = np.unique(identities)
    globals_out, parts_out, clear_out = [], [], []
    for identity in keys:
        selected = identities == identity
        globals_out.append(global_values[selected].mean(0))
        local = np.zeros(parts.shape[1:], dtype=parts.dtype)
        admitted = np.zeros(parts.shape[1], bool)
        for band in range(parts.shape[1]):
            views = selected & clear[:, band]
            if len(np.unique(frames[views])) >= minimum_moments:
                local[band] = parts[views, band].mean(0)
                admitted[band] = np.linalg.norm(local[band]) > 1e-12
        parts_out.append(local)
        clear_out.append(admitted)
    return keys, np.asarray(globals_out), np.asarray(parts_out), np.asarray(clear_out)
