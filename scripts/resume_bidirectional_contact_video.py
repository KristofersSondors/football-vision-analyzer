"""Resume only the unfinished model checks, preserving the stopped experiment.

The completed reverse-detail pass is checksum-bound and replayed exactly. The
contact witness, two classifiers and sequential pitch gates are evaluated again.
No training, new labels or default model promotion occurs.
"""

from pathlib import Path
from unittest.mock import patch

import check_bidirectional_contact_video as engine

from football_vision.detection.recorded_native import RecordedNativeDetail
from football_vision.ingestion import probe_video
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = engine.ROOT
STOPPED = ROOT / "outputs/experiments/bidirectional-contact-video-20261026-v1"
OUT = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1"


def validate_cache(stopped_policy, cached):
    plans = stopped_policy["search_requests"]
    if len(cached) != len(plans):
        raise ValueError("Incomplete saved native-window pass")
    for request, plan in zip(cached, plans, strict=True):
        for key in ("frame_index", "center", "last_box", "elapsed_reverse_seconds"):
            if request[key] != plan[key]:
                raise ValueError("Saved native search differs from frozen plan")
        if len(request["views"]) != len(plan["views"]):
            raise ValueError("Saved native-view count differs")
        for view, expected in zip(request["views"], plan["views"], strict=True):
            if any(view[key] != expected[key] for key in ("size", "origin", "extent")) or "proposals" not in view:
                raise ValueError("Saved native-window geometry differs")


def main():
    if OUT.exists() or read_json(STOPPED / "status.json")["status"] != "stopped_by_user":
        raise ValueError("Fresh resume output and stopped source run required")
    stopped_policy = read_json(STOPPED / "frozen-policy.json")
    protected = stopped_policy["protected_inputs"]
    for path, digest in protected.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"Stopped experiment input changed: {path}")
    cached = read_json(STOPPED / "reverse-detail-cache.json")
    validate_cache(stopped_policy, cached)
    for p in (Path(__file__), ROOT / "src/football_vision/detection/recorded_native.py",
        STOPPED / "frozen-policy.json", STOPPED / "reverse-detail-cache.json"):
        protected[str(p)] = sha256_file(p)
    metadata = probe_video(engine.SOURCE)
    recorded = RecordedNativeDetail(cached, fps=metadata.fps)
    real_factory = engine.RFDETRDetector
    detector_calls = []
    def factory(config):
        detector_calls.append(config.checkpoint_path)
        if len(detector_calls) == 1:
            if Path(config.checkpoint_path).name != "checkpoint_best_total.pth":
                raise ValueError("Unexpected detail detector requested")
            _write_json_atomic(OUT / "resume-provenance.json", {"protected_inputs": protected,
                "stopped_experiment": str(STOPPED), "replayed_stage": "completed reverse native detail pass",
                "fresh_stages": ["reverse contact witness", "both crop classifiers", "sequential frame-aware field gates"],
                "cache_hash_recorded_before_inference": True, "training_started": False,
                "reviewed_labels_used_for_search": False, "production_changed": False})
            return recorded
        if len(detector_calls) != 2:
            raise ValueError("Unexpected extra model pass")
        return real_factory(config)
    engine.OUT = OUT
    try:
        with patch.object(engine, "RFDETRDetector", side_effect=factory):
            engine.main()
        recorded.verify_complete()
        if read_json(OUT / "reverse-detail-cache.json") != cached:
            raise ValueError("Replayed native observation pass changed coordinates or scores")
        if not all(sha256_file(Path(p)) == digest for p, digest in protected.items()):
            raise ValueError("Resume input changed")
        report = read_json(OUT / "report.json")
        report["method"] = (
            "Checksum-bound accepted baseline/person and forward native observations replayed; "
            "completed reverse-detail model observations from stopped run replayed exactly. "
            "Contact-witness native inference, both classifiers and per-frame pitch gates freshly run. "
            "Same frozen bidirectional association; actual positions only, no truth search coordinates."
        )
        report["replayed_stage_exact_equality_verified"] = True
        report["resumed_from"] = str(STOPPED)
        report["resume_provenance_sha256"] = sha256_file(OUT / "resume-provenance.json")
        _write_json_atomic(OUT / "report.json", report)
    except BaseException as exc:
        if OUT.exists():
            _write_json_atomic(OUT / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
