from dataclasses import replace

import numpy as np
import pytest

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import (
    BallTrackingConfig,
    CorroboratedDetailConfig,
    FieldFilterConfig,
    PipelineConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.detail_fallback import select_unambiguous_corroborated_detail


def row(score=.8,box=None,**extra):
    return dict(image_id=1,score=score,bbox=box or [20.,30.,10.,10.],**extra)


class Source:
    name="test-observed-detector"

    def __init__(self,rows):
        self.rows,self.calls=rows,0

    def detect(self,frame,*,frame_index,timestamp_seconds):
        self.calls+=1
        return [Detection(f"f{frame_index}-{n}",frame_index,timestamp_seconds,"ball",p["score"],
            BoundingBox(p["bbox"][0],p["bbox"][1],p["bbox"][0]+p["bbox"][2],p["bbox"][1]+p["bbox"][3]),
            role=p.get("role","ball")) for n,p in enumerate(self.rows)]


class Verifier:
    def __init__(self,score=.9):
        self.score=score

    def score_boxes(self,frame,boxes):
        return [self.score]*len(boxes)


def adapter(primary=None,details=None,support=None,witness=None,score=.9):
    sources=[Source(x) for x in (primary or [],details or [],support or [],witness or [])]
    wrapped=CorroboratedDetailDetector(sources[0],lambda:sources[1],lambda:sources[2],lambda:sources[3],Verifier(score))
    return wrapped,sources


def test_primary_is_preserved_and_secondary_models_stay_unloaded():
    wrapped,sources=adapter(primary=[row()])
    out=wrapped.detect(np.zeros((100,100,3),np.uint8),frame_index=0,timestamp_seconds=0)
    assert out[0].confidence==.8
    assert wrapped.secondary is None
    assert [s.calls for s in sources]==[1,0,0,0]


def test_recovery_is_observed_and_requires_every_evidence_path():
    wrapped,_=adapter(details=[row(.7)],support=[row(.2)],witness=[row(.4)])
    out=wrapped.detect(np.zeros((100,100,3),np.uint8),frame_index=1,timestamp_seconds=.04)
    assert len(out)==1 and out[0].confidence==.7
    assert out[0].bbox==BoundingBox(20,30,30,40)
    assert "corroborated-detail" in out[0].detection_id
    assert wrapped.statistics["recovered_frames"]==1
    for values in ({"score":.1},{"support":[]},{"witness":[row(.29)]},{"details":[row(.59)]}):
        options={"details":[row(.7)],"support":[row(.2)],"witness":[row(.4)]}
        options.update(values)
        probe,_=adapter(**options)
        assert probe.detect(np.zeros((100,100,3),np.uint8),frame_index=1,timestamp_seconds=.04)==[]


def test_two_supported_objects_cause_abstention_not_highest_score_selection():
    proposals=[row(.9,crop_verifier_ball_score=.9),row(.8,[70.,70.,10.,10.],crop_verifier_ball_score=.9)]
    evidence=[row(.4),row(.4,[70.,70.,10.,10.])]
    assert select_unambiguous_corroborated_detail([],proposals,evidence,evidence,allow_detail=True)==[]
    assert select_unambiguous_corroborated_detail([row()],proposals,evidence,evidence,allow_detail=True)==[row()]
    duplicate=[proposals[0],row(.75,[21.,30.,10.,10.],crop_verifier_ball_score=.8)]
    assert len(select_unambiguous_corroborated_detail([],duplicate,evidence,evidence,allow_detail=True))==1


def recovery_config():
    return CorroboratedDetailConfig(enabled=True,primary_sha256="1"*64,
        detail_checkpoint_path="detail.pth",detail_checkpoint_sha256="2"*64,
        witness_checkpoint_path="witness.pth",witness_checkpoint_sha256="3"*64,
        head_path="head.pt",head_sha256="4"*64,backbone_path="backbone.pt",backbone_sha256="5"*64)


def test_field_and_startup_safety_cannot_be_silently_disabled():
    assert not PipelineConfig().corroborated_detail.enabled
    with pytest.raises(ValueError,match="SHA-256"):
        CorroboratedDetailConfig(enabled=True)
    with pytest.raises(ValueError,match="field filter"):
        PipelineConfig(corroborated_detail=recovery_config())
    field=FieldFilterConfig(enabled=True,normalized_polygon=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]])
    config=PipelineConfig(corroborated_detail=recovery_config(),field_filter=field,
                          ball_tracking=BallTrackingConfig(enabled=True,require_on_field_start=True))
    with pytest.raises(ValueError,match="on-field"):
        replace(config,ball_tracking=BallTrackingConfig())
    with pytest.raises(ValueError,match="ball tracker"):
        replace(config,ball_tracking=replace(config.ball_tracking,enabled=False))


def test_supported_ball_outside_manual_pitch_is_rejected_by_field_filter():
    box=[90.,90.,5.,5.]
    wrapped,_=adapter(details=[row(.8,box)],support=[row(.2,box)],witness=[row(.4,box)])
    image=np.zeros((100,100,3),np.uint8)
    output=wrapped.detect(image,frame_index=0,timestamp_seconds=0)
    assert output
    field=PitchRegionFilter(FieldFilterConfig(enabled=True,boundary_margin_pixels=0,
        normalized_polygon=[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]),width=100,height=100)
    accepted,rejected=field.partition(output,frame=image,timestamp_seconds=0)
    assert accepted==[] and rejected[0].participant_status=="off_field"
