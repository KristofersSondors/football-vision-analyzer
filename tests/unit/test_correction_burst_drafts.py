import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    'burst_drafts', Path(__file__).resolve().parents[2]/'scripts/draft_correction_burst.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_no_visible_evidence_abstains():
    assert module.locate(np.zeros((80,80,3),np.uint8),(40,40)) is None


def test_small_bright_component_has_local_box():
    frame = np.zeros((80,80,3),np.uint8)
    frame[38:43,38:44] = 240
    assert module.locate(frame,(40,40)) == [37,37,8,7]


def test_image_edge_abstains():
    assert module.locate(np.zeros((80,80,3),np.uint8),(0,0)) is None
