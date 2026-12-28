"""Opt-in partial-ball recovery; preserve old output and require new spatial evidence."""

from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.detail_fallback import select_unambiguous_corroborated_detail
from football_vision.training.integrity import sha256_file


class _ObservationRecorder:
    def __init__(self, detector):
        self.detector = detector
        self.last = None

    def detect(self, frame, **kwargs):
        self.last = self.detector.detect(frame, **kwargs)
        return self.last


def normalize_partial_verifier_frame(frame):
    """Match the project's cv2.imwrite JPEG95 review/training-image convention.

    Only auxiliary classification sees this lossy canonical view. Native detector
    inputs, box coordinates, original video and stored labels remain unchanged.
    This does not reveal hidden pixels or sharpen a blurry ball.
    """
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Cannot create canonical partial-verifier view")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != frame.shape:
        raise ValueError("Canonical partial-verifier view changed image geometry")
    return decoded


class PartialContactDetector:
    """No hidden-position estimates, frame-ID rules, or labels enter this adapter.

    A classifier alone is insufficient. Two detector checkpoints must agree at
    the observed location, with another scale supporting it. Existing accepted
    baseline detections are never rescored or removed. Downstream field gates
    still apply, including rejection of uncertain-boundary recovered proposals.
    """

    def __init__(self, baseline, partial_verifier, witness_factory, *, jpeg_normalization=False):
        if baseline.secondary is not None:
            raise ValueError("Wrap the baseline before its first inference")
        self.baseline = baseline
        self.verifier = partial_verifier
        self.witness_factory = witness_factory
        self.witness = None
        self.jpeg_normalization = jpeg_normalization
        self.partial_search_frames = 0
        self.partial_recovered_frames = 0
        self.last_recovered_detection_ids = set()
        baseline.factories = tuple(
            (lambda factory=factory: _ObservationRecorder(factory())) for factory in baseline.factories
        )

    @classmethod
    def from_config(cls, baseline, primary_config, recovery):
        for path, digest in ((recovery.partial_contact_head_path, recovery.partial_contact_head_sha256),
                             (recovery.partial_contact_witness_path, recovery.partial_contact_witness_sha256)):
            if sha256_file(Path(path)) != digest:
                raise ValueError("Partial-contact artifact checksum mismatch")
        if recovery.partial_contact_witness_sha256 in {
            recovery.primary_sha256, recovery.detail_checkpoint_sha256, recovery.witness_checkpoint_sha256
        }:
            raise ValueError("Partial-contact witness must use distinct trained checkpoint weights")
        from football_vision.detection.ball_crop_verifier import BallCropVerifier
        from football_vision.detection.factory import create_detector

        verifier = BallCropVerifier(recovery.partial_contact_head_path, recovery.backbone_path,
            expected_head_sha256=recovery.partial_contact_head_sha256,
            expected_backbone_sha256=recovery.backbone_sha256, device="cpu")
        witness_config = replace(primary_config, checkpoint_path=recovery.partial_contact_witness_path,
            threshold=.5, class_thresholds={0: .5}, inference_resolution=896,
            tiled_class_ids=[], nms_iou_threshold=.3)
        return cls(baseline, verifier, lambda: create_detector(witness_config),
                   jpeg_normalization=recovery.partial_contact_jpeg_normalization)

    @property
    def name(self):
        return f"research-partial-contact-v1:{self.baseline.name}"

    @property
    def statistics(self):
        return {**self.baseline.statistics,
                "recovered_frames": self.baseline.statistics["recovered_frames"] + self.partial_recovered_frames,
                "partial_contact_search_frames": self.partial_search_frames,
                "partial_contact_recovered_frames": self.partial_recovered_frames}

    def reset(self):
        self.baseline.reset()
        self.last_recovered_detection_ids.clear()

    def detect(self, frame, *, frame_index, timestamp_seconds):
        self.last_recovered_detection_ids.clear()
        if self.baseline.secondary:
            for model in self.baseline.secondary:
                model.last = None
        accepted = self.baseline.detect(frame, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
        if accepted:
            self.last_recovered_detection_ids = set(self.baseline.last_recovered_detection_ids)
            return accepted
        if not self.baseline.secondary or any(model.last is None for model in self.baseline.secondary):
            return []
        detail, support, _ = [self.baseline._rows(model.last, frame_index) for model in self.baseline.secondary]
        proposals = [p for p in detail if p["score"] >= .6]
        if not proposals:
            return []
        self.partial_search_frames += 1
        classifier_frame = normalize_partial_verifier_frame(frame) if self.jpeg_normalization else frame
        scores = self.verifier.score_boxes(classifier_frame, [p["bbox"] for p in proposals])
        proposals = [dict(p, crop_verifier_ball_score=s) for p, s in zip(proposals, scores, strict=True)]
        if not any(p["crop_verifier_ball_score"] >= .5 for p in proposals):
            return []
        if self.witness is None:
            self.witness = self.witness_factory()
        witness_detections = class_aware_nms(self.witness.detect(frame, frame_index=frame_index,
            timestamp_seconds=timestamp_seconds), iou_threshold=.3)
        witness = self.baseline._rows(witness_detections, frame_index)
        selected = select_unambiguous_corroborated_detail([], proposals, support,
            [p for p in witness if p["score"] >= .5], allow_detail=True)
        detections = []
        for index, p in enumerate(selected):
            x, y, w, h = p["bbox"]
            detections.append(Detection(f"f{frame_index:08d}-partial-contact-{index}", frame_index,
                timestamp_seconds, "ball", p["score"], BoundingBox(x, y, x + w, y + h).clipped(frame.shape[1], frame.shape[0]),
                role="ball", source_class_id=0))
        if detections:
            self.partial_recovered_frames += 1
            self.last_recovered_detection_ids = {d.detection_id for d in detections}
        return detections
