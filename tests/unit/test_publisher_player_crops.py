import numpy as np

from scripts.pilot_football_player_detector import crop_boxes


def test_publisher_export_clips_only_supplied_player_boxes():
    truth = np.array([[1000, 3, 90, 80, 30, 40], [1000, 7, 250, 80, 30, 40]], float)
    assert crop_boxes(truth, (100, 90, 200, 180)) == [(3, [0.0, 0.0, 20.0, 30.0])]
    assert crop_boxes(truth, (130, 90, 200, 180)) == []
    assert crop_boxes(np.empty((0, 6)), (100, 90, 200, 180)) == []
