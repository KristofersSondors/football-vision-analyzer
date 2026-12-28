import cv2
import numpy as np

from football_vision.context import CameraMotionCompensator


def test_camera_motion_maps_translated_point_back_near_world_position() -> None:
    first = np.zeros((180, 240, 3), dtype=np.uint8)
    for y in range(20, 170, 30):
        for x in range(20, 230, 30):
            cv2.circle(first, (x, y), 3, (255, 255, 255), -1)
    matrix = np.float32([[1, 0, 10], [0, 1, 0]])
    second = cv2.warpAffine(first, matrix, (240, 180))
    compensator = CameraMotionCompensator(max_points=100, scene_cut_threshold=100)

    compensator.update(first)
    update = compensator.update(second)
    world_point = update.transformation.rel_to_abs(
        np.asarray([[110.0, 90.0]], dtype=np.float64)
    )[0]

    assert not update.scene_cut
    assert np.allclose(world_point, [100.0, 90.0], atol=2.0)


def test_camera_motion_rebaselines_after_a_probable_cut() -> None:
    compensator = CameraMotionCompensator(max_points=100, scene_cut_threshold=40)
    compensator.update(np.zeros((90, 160, 3), dtype=np.uint8))

    update = compensator.update(np.full((90, 160, 3), 255, dtype=np.uint8))

    assert update.scene_cut
