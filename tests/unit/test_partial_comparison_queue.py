import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def worker(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("partial_comparison_worker",scripts/"compare_finished_partial_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_worker_waits_for_explicit_completion_not_sanity_metrics(worker):
    assert worker.training_phase({"status":"initialized","validation_metrics":{"f1":1}},True) == "waiting_for_training"
    assert worker.training_phase({"status":"completed"},False) == "completed"


@pytest.mark.parametrize("status,alive",[("failed",True),("interrupted",False),("initialized",False)])
def test_worker_never_evaluates_partial_or_failed_run(worker,status,alive):
    with pytest.raises(RuntimeError,match="did not complete"):
        worker.training_phase({"status":status},alive)
