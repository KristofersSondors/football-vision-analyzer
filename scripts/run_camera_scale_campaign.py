"""Run a bounded two-epoch camera-scale trial and only test a validation winner."""

import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from expanded_player_detector import ROOT
from fit_camera_scale_players import checked
from prepare_camera_scale_players import OUT
from test_camera_scale_players import record

from football_vision.pipeline import sha256_file


def save(state):
    path = OUT / "campaign-status.json"
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(state, indent=2), encoding="utf-8")
    partial.replace(path)


def main():
    checked()
    record()
    audit = json.loads((OUT / "dataset-independent-audit.json").read_text())
    if (
        audit["dataset_ledger_sha256"] != sha256_file(OUT / "dataset-ledger.json")
        or not audit["original_validation_unchanged"]
    ):
        raise ValueError("Dataset audit missing or stale")
    if not json.loads((OUT / "control-replay.json").read_text())["unchanged_controls_verified"]:
        raise ValueError("Reproduce both old controls before fitting")
    lock = OUT / "controller.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started": datetime.now(UTC).isoformat()}, stream)
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    state = {
        "status": "running",
        "started": datetime.now(UTC).isoformat(),
        "controller_pid": os.getpid(),
        "controller_sha256": sha256_file(Path(__file__)),
        "stages": [],
        "default_changed": False,
    }
    child = None
    save(state)
    try:
        for script, stage in [
            ("fit_camera_scale_players.py", "fit"),
            ("fit_camera_scale_players.py", "select"),
            ("test_camera_scale_players.py", "test"),
            ("verify_camera_scale_campaign.py", "verify"),
        ]:
            if stage == "test" and not (OUT / "candidate.json").exists():
                state["stages"].append(
                    {"stage": "test", "status": "skipped_no_validation_passing_candidate"}
                )
                save(state)
                continue
            path = logs / f"{stage}-01.log"
            started = time.perf_counter()
            arguments = [
                str(ROOT / ".venv/Scripts/python.exe"),
                "-u",
                str(ROOT / "scripts" / script),
            ]
            if stage != "verify":
                arguments.append(stage)
            with path.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(
                    arguments,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                entry = {"stage": stage, "status": "running", "pid": child.pid, "log": str(path)}
                state["stages"].append(entry)
                state["active_stage"] = stage
                save(state)
                code = child.wait()
            entry.update(
                status="completed" if code == 0 else "failed",
                exit_code=code,
                elapsed_seconds=time.perf_counter() - started,
            )
            save(state)
            child = None
            if code != 0:
                raise RuntimeError(f"Camera trial stage {stage} failed; see {path}")
        verified = json.loads((OUT / "verification.json").read_text())
        state.update(
            status="completed",
            finished=datetime.now(UTC).isoformat(),
            active_stage=None,
            validation_passed=(OUT / "candidate.json").exists(),
            full_video_tests_ran=verified["full_video_tests_ran"],
            passing_arms_on_both=verified["passing_arms_on_both"],
        )
        save(state)
        print("CAMERA SCALE TRIAL COMPLETED", json.dumps(state), flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        state.update(status="failed", error=repr(error))
        save(state)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
