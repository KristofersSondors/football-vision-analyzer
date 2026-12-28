"""Detector adapter for the explicitly enabled bounded native-crop research mode."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.motion_detail import MotionDetailRecovery
from football_vision.training.integrity import sha256_file


class MotionDetailDetector:
    def __init__(self,detector,verifier):
        self.detector,self.verifier = detector,verifier
        self.recovery = None
        self.shape = None
        self.gray = None
        self.statistics = {"frames":0,"crop_search_frames":0,"recovered_frames":0}

    @classmethod
    def from_config(cls,detector_config,detail_config):
        if (detector_config is None or detector_config.backend != "rfdetr"
                or detector_config.checkpoint_path is None
                or detector_config.inference_resolution != 896
                or detector_config.class_map != {0:"ball"}
                or detector_config.threshold != .5
                or any(value != .5 for value in detector_config.class_thresholds.values())
                or detector_config.tiled_class_ids):
            raise ValueError("Motion detail requires a ball-only 896 checkpoint and primary threshold 0.5, without tiling")
        if sha256_file(Path(detector_config.checkpoint_path)) != detail_config.checkpoint_sha256:
            raise ValueError("Motion-detail checkpoint checksum mismatch")
        from football_vision.detection.ball_crop_verifier import BallCropVerifier
        from football_vision.detection.factory import create_detector
        verifier = BallCropVerifier(detail_config.head_path,detail_config.backbone_path,
            expected_head_sha256=detail_config.head_sha256,
            expected_backbone_sha256=detail_config.backbone_sha256)
        detector = create_detector(replace(detector_config,threshold=.05,class_thresholds={0:.05}))
        return cls(detector,verifier)

    @property
    def name(self):
        return f"research-motion-detail-v1:{self.detector.name}"

    def reset(self):
        if self.recovery is not None:
            self.recovery.reset()
        self.gray = None

    @staticmethod
    def _rows(observations,index,left=0,top=0):
        return [{"image_id":index,"category_id":1,"score":d.confidence,
                 "bbox":[d.bbox.x1+left,d.bbox.y1+top,d.bbox.width,d.bbox.height],"role":d.role}
                for d in observations if d.label == "ball"]

    def detect(self,frame,*,frame_index,timestamp_seconds):
        height,width = frame.shape[:2]
        if self.shape != (height,width):
            self.recovery = MotionDetailRecovery(width,height)
            self.shape = (height,width)
            self.gray = None
        gray = cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY)
        cut = self.gray is not None and float(np.abs(gray.astype(float)-self.gray.astype(float)).mean()) > 30
        self.gray = gray
        raw = class_aware_nms(self.detector.detect(frame,frame_index=frame_index,
            timestamp_seconds=timestamp_seconds),iou_threshold=.3)
        primary = [d for d in raw if d.label == "ball" and d.confidence >= .5]
        def observe(predicted):
            self.statistics["crop_search_frames"] += 1
            views = []
            for size in (320,640):
                sx,sy = min(size,width),min(size,height)
                left = max(0,min(width-sx,round(predicted[0]-sx/2)))
                top = max(0,min(height-sy,round(predicted[1]-sy/2)))
                ds = class_aware_nms(self.detector.detect(frame[top:top+sy,left:left+sx],
                    frame_index=frame_index,timestamp_seconds=timestamp_seconds),iou_threshold=.3)
                rows = self._rows(ds,frame_index,left,top)
                high = [r for r in rows if r["score"] >= .6]
                scores = self.verifier.score_boxes(frame,[r["bbox"] for r in high])
                scored = {tuple(r["bbox"]):v for r,v in zip(high,scores,strict=True)}
                views.append([dict(r,crop_verifier_ball_score=scored.get(tuple(r["bbox"]))) for r in rows])
            return views
        selected = self.recovery.update(self._rows(primary,frame_index),timestamp=timestamp_seconds,
                                         observe_crops=observe,cut=cut)
        self.statistics["frames"] += 1
        if primary:
            return primary
        if not selected:
            return []
        self.statistics["recovered_frames"] += 1
        result = []
        for j,p in enumerate(selected):
            x,y,w,h = p["bbox"]
            result.append(Detection(f"f{frame_index:08d}-motion-detail-{j}",frame_index,timestamp_seconds,
                "ball",p["score"],BoundingBox(x,y,x+w,y+h).clipped(width,height),source_class_id=0,role="ball"))
        return result
