import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location("probe",Path(__file__).parents[2]/"scripts/probe_candidate_verifier.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_probe_fits_separable_examples():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    y=np.array([0,0,1,1])
    weights=module.fit_probe(x,y)
    assert np.array_equal(module.predict_probe(x,weights)>=0,y.astype(bool))


def test_both_classes_required():
    with pytest.raises(ValueError):
        module.fit_probe(np.ones((3,2)),np.ones(3))


def test_features_finite_and_motion_separate():
    images=[np.zeros((128,128,3),dtype=np.uint8) for _ in range(5)]
    static=module.features(images,False)
    temporal=module.features(images,True)
    assert len(temporal)>len(static)
    assert np.isfinite(temporal).all()
    assert not temporal.any()


def test_counts_distinguish_boot_rejection_from_ball_loss():
    assert module.counts(np.array([1,1,0,0]),np.array([True,False,True,False])) == {
        "real_candidates":2,"distractors":2,"balls_kept":1,"balls_rejected":1,
        "distractors_kept":1,"distractors_rejected":1}
