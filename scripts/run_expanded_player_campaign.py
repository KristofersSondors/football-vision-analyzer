"""Sequential local-GPU campaign with durable stage logs and no automatic deployment."""

import os
import subprocess
import sys
import time

import psutil
from expanded_player_detector import OUT, ROOT, plan, write


def main():
    plan()
    logs = OUT / "campaign-logs"
    logs.mkdir(exist_ok=True)
    status_path = OUT / "campaign-status.json"
    if status_path.exists():
        raise ValueError(
            "Campaign already started; inspect status before continuing, do not duplicate it"
        )
    stages = [
        ("detector-fit", ["expanded_player_detector.py", "train"]),
        ("validation-calibration", ["calibrate_expanded_detector.py", "run"]),
        ("predicted-crop-mining", ["train_detector_crop_identity.py", "mine"]),
        ("identity-native-pixels", ["train_detector_crop_identity.py", "pixels"]),
        ("identity-fit", ["train_detector_crop_identity.py", "train"]),
        (
            "long-trained-validation",
            ["evaluate_expanded_players.py", "trained", "--match", "118575"],
        ),
        ("freeze-full-association", ["evaluate_expanded_identity.py", "prepare"]),
        ("prospective-baseline", ["evaluate_expanded_players.py", "baseline", "--match", "132831"]),
        ("prospective-trained", ["evaluate_expanded_players.py", "trained", "--match", "132831"]),
        ("detector-comparison", ["evaluate_expanded_players.py", "compare"]),
        ("long-identity-features", ["evaluate_expanded_identity.py", "features"]),
        ("full-appearance-comparison", ["evaluate_expanded_identity.py", "evaluate"]),
    ]
    status = {
        "status": "waiting_for_existing_baseline",
        "pid": os.getpid(),
        "completed_stages": [],
        "default_changed": False,
        "final_reserve_opened": False,
    }
    write(status_path, status)
    started = time.perf_counter()
    baseline = OUT / "long-evaluation/118575/baseline/metrics.json"
    while not baseline.exists():
        running = any(
            "evaluate_expanded_players.py" in " ".join(p.info.get("cmdline") or [])
            and "baseline" in " ".join(p.info.get("cmdline") or [])
            for p in psutil.process_iter(["cmdline"])
        )
        if not running or time.perf_counter() - started > 1800:
            status.update(
                status="blocked_by_baseline_failure",
                reason="Baseline stopped or timed out; no training launched",
            )
            write(status_path, status, exclusive=False)
            raise RuntimeError(status["reason"])
        time.sleep(2)
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for name, arguments in stages:
        status.update(status="running", stage=name, elapsed_seconds=time.perf_counter() - started)
        write(status_path, status, exclusive=False)
        print("CAMPAIGN STAGE", name, flush=True)
        path = logs / f"{name}.log"
        with path.open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "scripts" / arguments[0]), *arguments[1:]],
                cwd=ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            status["child_pid"] = process.pid
            write(status_path, status, exclusive=False)
            try:
                code = process.wait()
            except BaseException:
                # Do not leave an untracked training child after a controller interruption.
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
                status.update(status="interrupted", stage=name)
                write(status_path, status, exclusive=False)
                raise
        if code:
            status.update(status="failed", stage=name, exit_code=code, log=str(path))
            write(status_path, status, exclusive=False)
            raise RuntimeError(f"Campaign stage {name} failed; inspect {path}")
        status["completed_stages"].append(name)
    status.update(status="completed", elapsed_seconds=time.perf_counter() - started)
    status.pop("child_pid", None)
    write(status_path, status, exclusive=False)
    print("CAMPAIGN FINISHED; inspect measured comparisons, not a default promotion", flush=True)


if __name__ == "__main__":
    main()
