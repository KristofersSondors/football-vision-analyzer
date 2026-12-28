"""Run real fine-tuning, validation-only selection and both frozen video tests in order."""

import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from evaluate_hard_player_detector import locked
from expanded_player_detector import ROOT
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT

from football_vision.pipeline import sha256_file


def save(value):
    path = OUT / "campaign-status.json"
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def already_complete(stage):
    if stage == "fit":
        path = OUT / "fit-completed.json"
        if not path.exists():
            return False
        receipt = json.loads(path.read_text())
        for epoch in receipt["epochs"]:
            if (
                sha256_file(Path(epoch["checkpoint"])) != epoch["sha256"]
                or not epoch["changed_backbone_tensors"]
                or not epoch["changed_head_tensors"]
            ):
                raise ValueError("Completed fit proof changed")
        return True
    if stage == "select":
        path = OUT / "candidate.json"
        if not path.exists():
            return False
        value = json.loads(path.read_text())
        if sha256_file(Path(value["checkpoint"])) != value["sha256"]:
            raise ValueError("Validation-selected model changed")
        return True
    if stage == "acquire":
        candidate = json.loads((OUT / "candidate.json").read_text())
        for match in ["118575", "132831"]:
            path = OUT / "raw" / match / "manifest.json"
            if not path.exists():
                return False
            value = json.loads(path.read_text())
            if value["candidate_sha256"] != candidate["sha256"]:
                raise ValueError("Video inference belongs to another model")
            for chunk in value["chunks"]:
                if sha256_file(path.parent / chunk["file"]) != chunk["sha256"]:
                    raise ValueError("Completed video chunk changed")
        return True
    path = OUT / "evaluation/comparison.json"
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    for match, arms in value["sequences"].items():
        for name, arm in arms.items():
            if (
                sha256_file(path.parent / match / name / "predictions.jsonl")
                != arm["predictions_sha256"]
            ):
                raise ValueError("Scored predictions changed")
    return True


def main():
    checked()
    locked()
    if not (OUT / "control-replay/receipt.json").exists():
        raise ValueError("Reproduce both old controls before starting new training")
    lock = OUT / "controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started": datetime.now(UTC).isoformat()}, stream)
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    presets = [
        ROOT / "configs/player-high-detail-night.json",
        ROOT / "configs/player-high-detail-day-118575.json",
    ]
    original_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in presets}
    state = {
        "status": "running",
        "started": datetime.now(UTC).isoformat(),
        "controller_pid": os.getpid(),
        "stages": [],
        "default_changed": False,
        "controller_sha256": sha256_file(Path(__file__)),
    }
    save(state)
    child = None
    try:
        for script, stage in [
            ("fit_hard_player_detector.py", "fit"),
            ("fit_hard_player_detector.py", "select"),
            ("evaluate_hard_player_detector.py", "acquire"),
            ("evaluate_hard_player_detector.py", "evaluate"),
        ]:
            if already_complete(stage):
                state["stages"].append({"stage": stage, "status": "verified_completed"})
                continue
            path = logs / f"{stage}-{len(list(logs.glob(stage + '-*.log'))) + 1:02d}.log"
            started = time.perf_counter()
            with path.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(
                    [
                        str(ROOT / ".venv/Scripts/python.exe"),
                        "-u",
                        str(ROOT / "scripts" / script),
                        stage,
                    ],
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                entry = {"stage": stage, "status": "running", "pid": child.pid, "log": str(path)}
                state["stages"].append(entry)
                state["active_stage"] = stage
                save(state)
                print("FOCUSED CAMPAIGN", stage, "pid", child.pid, "log", path, flush=True)
                code = child.wait()
            entry.update(
                status="completed" if code == 0 else "failed",
                exit_code=code,
                elapsed_seconds=time.perf_counter() - started,
            )
            save(state)
            child = None
            if code != 0:
                raise RuntimeError(f"Stage {stage} failed; see {path}")
            if not already_complete(stage):
                raise ValueError(f"Stage {stage} returned without verified output")
        for relative, checksum in original_hashes.items():
            if sha256_file(ROOT / relative) != checksum:
                raise ValueError("Selected preset changed during experimental campaign")
        state.update(
            status="completed",
            finished=datetime.now(UTC).isoformat(),
            active_stage=None,
            preset_hashes_unchanged=True,
            results=str(OUT / "evaluation/comparison.json"),
        )
        save(state)
        print("FOCUSED TRAINING AND BOTH TESTS COMPLETED", flush=True)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        state.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=repr(exc),
        )
        save(state)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
