import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from football_vision.common.schemas import BoundingBox, Detection


@pytest.fixture
def verifier(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "focused_campaign_verifier", folder / "verify_focused_player_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measurement_provenance_ignores_only_identity_and_derived_fields(verifier):
    row = Detection("source", 1, 0.04, "player", 0.75, BoundingBox(0, 0, 10, 30), source_class_id=0)
    tracked = replace(row, track_id=12, raw_track_id=5, field_filter_accepted=True)
    assert verifier.measurement_key(row) == verifier.measurement_key(tracked)
    assert verifier.measurement_key(row) != verifier.measurement_key(replace(row, confidence=0.8))
    assert verifier.measurement_key(row) != verifier.measurement_key(
        replace(row, bbox=BoundingBox(0, 0, 10, 31))
    )
    assert verifier.measurement_key(row) != verifier.measurement_key(
        replace(row, timestamp_seconds=0.05)
    )


def test_wait_rejects_a_stale_running_status(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "load", lambda _: {"status": "running", "controller_pid": 17})
    monkeypatch.setattr(verifier.psutil, "pid_exists", lambda _: False)
    with pytest.raises(ValueError, match="disappeared"):
        verifier.wait_for_completion()


def test_wait_allows_completion_racing_with_controller_exit(verifier, monkeypatch):
    states = iter([{"status": "running", "controller_pid": 17}, {"status": "completed"}])
    monkeypatch.setattr(verifier, "load", lambda _: next(states))
    monkeypatch.setattr(verifier.psutil, "pid_exists", lambda _: False)
    verifier.wait_for_completion()


def test_wait_rejects_a_reused_controller_pid(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "load", lambda _: {"status": "running", "controller_pid": 17})
    monkeypatch.setattr(verifier.psutil, "pid_exists", lambda _: True)

    class AnotherProcess:
        def cmdline(self):
            return ["python.exe", "unrelated.py"]

    monkeypatch.setattr(verifier.psutil, "Process", lambda _: AnotherProcess())
    with pytest.raises(ValueError, match="another process"):
        verifier.wait_for_completion()


def test_wait_never_treats_failure_as_completed_training(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "load", lambda _: {"status": "failed", "error": "GPU failure"})
    with pytest.raises(ValueError, match="stopped"):
        verifier.wait_for_completion()
