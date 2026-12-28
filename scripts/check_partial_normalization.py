"""Repeat the fixed witness screen with the training/export JPEG95 input convention."""

import check_partial_contact_witness as experiment

from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    experiment.OUT = experiment.ROOT / "outputs/experiments/partial-normalization-20261026-v1"
    original = experiment.crop_pair
    experiment.crop_pair = lambda frame, box: original(normalize_partial_verifier_frame(frame), box)
    experiment.main()
    _write_json_atomic(experiment.OUT / "normalization.json", {
        "preprocessing": "Full-frame JPEG quality95 canonical view for new auxiliary classifier only; native detector inputs and coordinates unchanged",
        "basis": "Matches cv2.imwrite review/training-image convention; diagnosed native/JPEG score difference .441/.542 on the same actual ball. No threshold change or quality sweep.",
        "preset": "configs/ball-partial-contact-research-v2.json",
        "preset_sha256": sha256_file(experiment.ROOT / "configs/ball-partial-contact-research-v2.json"),
        "default_changed": False})


if __name__ == "__main__":
    main()
