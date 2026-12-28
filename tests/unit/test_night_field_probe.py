"""Regression checks for the diagnostic association, not model accuracy."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'night_field_probe', Path(__file__).resolve().parents[2]/'scripts/probe_night_field_acquisition.py'
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def point(x=0, size=8):
    return {'bbox':[x,0,size,size],'confidence':.7}


def test_stationary_ball_can_form_tracklet():
    frames=[{'frame':i,'proposals':[point()]} for i in range(4)]
    assert [len(p) for p in probe.associate(frames)] == [4]


def test_missing_frame_is_not_interpolated():
    frames=[{'frame':0,'proposals':[point()]},{'frame':1,'proposals':[]},
            {'frame':2,'proposals':[point()]}]
    assert [len(p) for p in probe.associate(frames)] == [1,1]


def test_large_jump_and_scale_change_are_rejected():
    assert not probe.compatible(point(), point(25))
    assert not probe.compatible(point(), point(size=20))


def test_competing_proposals_have_one_to_one_assignment():
    frames=[{'frame':0,'proposals':[point(0),point(10)]},
            {'frame':1,'proposals':[point(2)]}]
    paths=probe.associate(frames)
    assert sorted(len(p) for p in paths)==[1,2]
    assert sum(d['frame']==1 for p in paths for d in p)==1
