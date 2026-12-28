import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("preprocessing",Path(__file__).parents[2]/"scripts/compare_ball_preprocessing.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("mode",["raw","gamma","clahe"])
def test_transform_preserves_geometry_dtype_and_input(mode):
    original = np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
    before = original.copy()
    result = module.transform(original,mode)
    assert result.shape == original.shape and result.dtype == np.uint8
    assert np.array_equal(original,before)


def test_gamma_brightens_without_creating_geometry():
    original = np.full((20,20,3),64,dtype=np.uint8)
    result = module.transform(original,"gamma")
    assert np.all(result > original)


def test_unknown_transform_rejected():
    with pytest.raises(ValueError):
        module.transform(np.zeros((10,10,3),dtype=np.uint8),"invent-details")
