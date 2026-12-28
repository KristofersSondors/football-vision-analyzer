"""Opt-in same-frame recovery using frozen, distinct observation paths.

This is not an active/spare-ball classifier. The pipeline requires its existing
field filter and on-field-start gate. Supported competing objects cause abstention.
"""
from dataclasses import replace
from pathlib import Path

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.detail_fallback import select_unambiguous_corroborated_detail
from football_vision.training.integrity import sha256_file


class CorroboratedDetailDetector:
    def __init__(self,primary,detail_factory,support_factory,witness_factory,verifier):
        self.primary,self.verifier=primary,verifier
        self.factories=(detail_factory,support_factory,witness_factory)
        self.secondary=None
        self.last_recovered_detection_ids=set()
        self.statistics={"frames":0,"detail_search_frames":0,"recovered_frames":0}

    @classmethod
    def from_config(cls,primary_config,recovery):
        if (primary_config is None or primary_config.backend!="rfdetr"
                or primary_config.checkpoint_path is None or primary_config.class_map!={0:"ball"}
                or primary_config.inference_resolution!=896 or primary_config.threshold!=.5
                or any(v!=.5 for v in primary_config.class_thresholds.values())
                or primary_config.tiled_class_ids):
            raise ValueError("Corroborated detail requires a ball-only full896 checkpoint at .50")
        artifacts=((primary_config.checkpoint_path,recovery.primary_sha256),
            (recovery.detail_checkpoint_path,recovery.detail_checkpoint_sha256),
            (recovery.witness_checkpoint_path,recovery.witness_checkpoint_sha256),
            (recovery.head_path,recovery.head_sha256),(recovery.backbone_path,recovery.backbone_sha256))
        for path,digest in artifacts:
            if sha256_file(Path(path))!=digest:
                raise ValueError("Corroborated-detail artifact checksum mismatch")
        if recovery.detail_checkpoint_sha256==recovery.witness_checkpoint_sha256:
            raise ValueError("Different checkpoint required for witness corroboration")
        from football_vision.detection.ball_crop_verifier import BallCropVerifier
        from football_vision.detection.factory import create_detector
        verifier=BallCropVerifier(recovery.head_path,recovery.backbone_path,
            expected_head_sha256=recovery.head_sha256,expected_backbone_sha256=recovery.backbone_sha256)
        secondary=replace(primary_config,checkpoint_path=recovery.detail_checkpoint_path,
            threshold=.6,class_thresholds={0:.6},nms_iou_threshold=.3,tiled_class_ids=[0],
            tile_rows=2,tile_columns=2,tile_overlap_ratio=.2,tiled_fallback_threshold=None)
        full=replace(secondary,inference_resolution=1280,threshold=.05,class_thresholds={0:.05},tiled_class_ids=[])
        witness=replace(full,checkpoint_path=recovery.witness_checkpoint_path,inference_resolution=896,
            threshold=.30,class_thresholds={0:.30})
        baseline = cls(create_detector(primary_config),lambda:create_detector(secondary),
                       lambda:create_detector(full),lambda:create_detector(witness),verifier)
        if recovery.partial_contact_enabled:
            from football_vision.detection.partial_contact_detector import PartialContactDetector

            return PartialContactDetector.from_config(baseline, primary_config, recovery)
        return baseline

    @property
    def name(self):
        return f"research-corroborated-detail-v1:{self.primary.name}"

    def reset(self):
        # Stateless same-frame selection; nothing is extrapolated across a cut.
        pass

    @staticmethod
    def _rows(ds,index):
        return [{"image_id":index,"category_id":1,"score":d.confidence,"role":d.role,
                 "bbox":[d.bbox.x1,d.bbox.y1,d.bbox.width,d.bbox.height]} for d in ds if d.label=="ball"]

    def detect(self,frame,*,frame_index,timestamp_seconds):
        self.last_recovered_detection_ids.clear()
        self.statistics["frames"]+=1
        primary=class_aware_nms(self.primary.detect(frame,frame_index=frame_index,
            timestamp_seconds=timestamp_seconds),iou_threshold=.3)
        primary=[d for d in primary if d.label=="ball" and d.confidence>=.5]
        if primary:
            return primary
        self.statistics["detail_search_frames"]+=1
        if self.secondary is None:
            self.secondary=tuple(factory() for factory in self.factories)
        detail,support,witness=[class_aware_nms(model.detect(frame,frame_index=frame_index,
            timestamp_seconds=timestamp_seconds),iou_threshold=.3) for model in self.secondary]
        proposals=[p for p in self._rows(detail,frame_index) if p["score"]>=.6]
        scores=self.verifier.score_boxes(frame,[p["bbox"] for p in proposals])
        proposals=[dict(p,crop_verifier_ball_score=s) for p,s in zip(proposals,scores,strict=True)]
        selected=select_unambiguous_corroborated_detail([],proposals,self._rows(support,frame_index),
            [p for p in self._rows(witness,frame_index) if p["score"]>=.30],allow_detail=True)
        result=[]
        for i,p in enumerate(selected):
            x,y,w,h=p["bbox"]
            result.append(Detection(f"f{frame_index:08d}-corroborated-detail-{i}",frame_index,
                timestamp_seconds,"ball",p["score"],BoundingBox(x,y,x+w,y+h).clipped(frame.shape[1],frame.shape[0]),
                role="ball",source_class_id=0))
        if result:
            self.statistics["recovered_frames"]+=1
            self.last_recovered_detection_ids={d.detection_id for d in result}
        return result
