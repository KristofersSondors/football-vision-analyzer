import numpy as np
import pytest

from football_vision.tracking.spatial_visibility import (
    clear_crop_bands,
    masked_similarity,
    rectangle_union_area,
    region_prototypes,
)


def test_overlapping_occluders_are_not_double_counted():
    assert rectangle_union_area([(0, 0, 2, 2), (1, 0, 3, 2)]) == 6
    assert rectangle_union_area([]) == 0


def test_only_overlapped_bands_are_excluded_and_empty_frames_are_supported():
    mask = clear_crop_bands([[10, 0, 20, 40], [10, 20, 20, 40]], image_size=(100, 100))
    assert mask[0].tolist() == [True, True, False, False]
    assert mask[1].tolist() == [False] * 4
    assert clear_crop_bands(np.empty((0, 4)), image_size=(100, 100)).shape == (0, 4)


def test_native_picture_truncation_is_not_mistaken_for_clear_detail():
    mask = clear_crop_bands([[10, -10, 20, 30]], image_size=(100, 100))
    assert mask[0].tolist() == [False, True, True, True]


def test_excluded_bands_cannot_influence_pairwise_similarity():
    global_values = np.asarray([[1.0, 0]])
    parts = np.asarray([[[1.0, 0], [0, 1]]])
    mask = np.asarray([[True, False]])
    first = masked_similarity(global_values, parts, mask, global_values, parts, mask)
    changed = parts.copy()
    changed[0, 1] = [-100, -100]
    second = masked_similarity(global_values, changed, mask, global_values, parts, mask)
    assert np.array_equal(first, second)
    assert np.allclose(first, 1)


def test_no_mutual_detail_falls_back_to_global_without_inventing_negative_evidence():
    q, r = np.asarray([[1.0, 0]]), np.asarray([[0.0, 1]])
    parts, mask = np.ones((1, 4, 2)), np.zeros((1, 4), bool)
    assert np.allclose(masked_similarity(q, parts, mask, r, parts, mask), 0)


def test_prototypes_require_distinct_moments_not_duplicate_augmented_views():
    global_values, parts = np.ones((4, 2)), np.ones((4, 4, 2))
    ids = np.ones(4, int)
    clear = np.ones((4, 4), bool)
    keys, _, _, accepted = region_prototypes(global_values, parts, clear, ids, [1, 1, 2, 2])
    assert keys.tolist() == [1]
    assert not accepted.any()
    assert region_prototypes(global_values, parts, clear, ids, [1, 2, 3, 4])[-1].all()


@pytest.mark.parametrize("boxes", [[[10, 0, 9, 40]], [[0, 0, np.nan, 4]]])
def test_invalid_geometry_fails_closed(boxes):
    with pytest.raises(ValueError):
        clear_crop_bands(boxes, image_size=(100, 100))
