"""Resume verified unfinished stages without repeating completed detector training."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
from expanded_player_detector import OUT, ROOT, plan, write

from football_vision.pipeline import sha256_file
from football_vision.training.configuration_integrity import json_configuration_matches

COMPLETED_PREFIX = ["detector-fit", "validation-calibration"]
STAGES = [
    (
        "predicted-crop-mining",
        ["train_detector_crop_identity.py", "mine"],
        "identity/mining/manifest.json",
    ),
    (
        "identity-native-pixels",
        ["train_detector_crop_identity.py", "pixels"],
        "identity/pixels/manifest.json",
    ),
    ("identity-fit", ["train_detector_crop_identity.py", "train"], "identity/comparison.json"),
    (
        "long-trained-validation",
        ["evaluate_expanded_players.py", "trained", "--match", "118575"],
        "long-evaluation/118575/trained/metrics.json",
    ),
    (
        "freeze-full-association",
        ["evaluate_expanded_identity.py", "prepare"],
        "identity-runtime/locked-plan.json",
    ),
    (
        "prospective-baseline",
        ["evaluate_expanded_players.py", "baseline", "--match", "132831"],
        "long-evaluation/132831/baseline/metrics.json",
    ),
    (
        "prospective-trained",
        ["evaluate_expanded_players.py", "trained", "--match", "132831"],
        "long-evaluation/132831/trained/metrics.json",
    ),
    (
        "detector-comparison",
        ["evaluate_expanded_players.py", "compare"],
        "long-evaluation/comparison.json",
    ),
    (
        "long-identity-features",
        ["evaluate_expanded_identity.py", "features"],
        "identity-runtime/features/132831/manifest.json",
    ),
    (
        "full-appearance-comparison",
        ["evaluate_expanded_identity.py", "evaluate"],
        "identity-runtime/evaluation/comparison.json",
    ),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_status(path, value):
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix="campaign-status-",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


@contextmanager
def campaign_lock(folder):
    with (folder / "campaign-controller.lock").open("a+b") as guard:
        if guard.seek(0, 2) == 0:
            guard.write(b"\0")
            guard.flush()
        guard.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another controller owns this campaign") from exc
        try:
            yield
        finally:
            guard.seek(0)
            if os.name == "nt":
                msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def verify_completed_detector(folder):
    candidate = read(folder / "candidate.json")
    checkpoint = Path(candidate["checkpoint"]).resolve()
    if (
        not checkpoint.is_relative_to(folder.resolve() / "training")
        or sha256_file(checkpoint) != candidate["sha256"]
    ):
        raise ValueError("Saved detector checkpoint changed or is outside this campaign")
    if read(folder / "status.json")["status"] != "detector_training_completed":
        raise ValueError("Detector training did not finish")
    calibration = read(folder / "operating-point.json")
    if calibration["candidate_sha256"] != candidate["sha256"] or calibration[
        "plan_sha256"
    ] != sha256_file(folder / "operating-point-plan.json"):
        raise ValueError("Calibration is not bound to the saved detector and protocol")
    return candidate["sha256"]


def verify_identity_repair(original, current):
    original, current = original.copy(), current.copy()
    original.pop("source_sha256")
    current.pop("source_sha256")
    current.pop("json_roundtrip_repair")
    if not json_configuration_matches(original, current):
        raise ValueError("The representation repair changed the model/data/training protocol")


def remaining_stages(status, folder):
    names = COMPLETED_PREFIX + [v[0] for v in STAGES]
    done = status.get("completed_stages", [])
    if done != names[: len(done)] or len(done) < len(COMPLETED_PREFIX):
        raise ValueError("Completed stages are not the expected verified prefix")
    for name, _, proof in STAGES[: len(done) - len(COMPLETED_PREFIX)]:
        receipt = status.get("stage_receipts", {}).get(name)
        if not receipt or sha256_file(folder / proof) != receipt["proof_sha256"]:
            raise ValueError(
                "A completed-stage receipt changed; do not repeat or silently accept it"
            )
    return STAGES[len(done) - len(COMPLETED_PREFIX) :]


def stop_owned_worker(process):
    try:
        parent = psutil.Process(process.pid)
        owned = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for worker in reversed(owned):
        try:
            worker.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=10)
    for worker in alive:
        try:
            worker.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=20)


def main():
    with campaign_lock(OUT):
        plan()
        from train_detector_crop_identity import plan as identity_plan

        identity_plan()
        checksum = verify_completed_detector(OUT)
        original_plan = OUT / "repair-v1/original-identity-plan.json"
        verify_identity_repair(read(original_plan), read(OUT / "identity/locked-plan.json"))
        repair_receipt = OUT / "repair-v1/repair-receipt.json"
        if not repair_receipt.exists():
            source_hashes = {}
            for path in [
                Path(__file__),
                ROOT / "scripts/train_detector_crop_identity.py",
                ROOT / "scripts/evaluate_expanded_players.py",
                ROOT / "src/football_vision/training/configuration_integrity.py",
            ]:
                relative = path.relative_to(ROOT)
                target = OUT / "repair-v1/source-snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError("Repair snapshot already exists without a receipt")
                shutil.copy2(path, target)
                source_hashes[relative.as_posix()] = sha256_file(path)
            write(
                repair_receipt,
                {
                    "original_identity_plan_sha256": sha256_file(original_plan),
                    "repaired_identity_plan_sha256": sha256_file(OUT / "identity/locked-plan.json"),
                    "preserved_detector_sha256": checksum,
                    "preserved_calibration_sha256": sha256_file(OUT / "operating-point.json"),
                    "source_sha256": source_hashes,
                    "training_data_hyperparameters_and_evaluation_boundaries_unchanged": True,
                    "limits": "Representation comparison and controller repair only; no detector retraining, threshold retuning, source-pixel or label changes, or automatic deployment.",
                },
            )
        status_path = OUT / "campaign-status.json"
        previous = read(status_path)
        pending = remaining_stages(previous, OUT)
        if not pending:
            print("All campaign stages already completed", flush=True)
            return
        if previous["status"] not in {"failed", "interrupted"}:
            raise ValueError("Resume requires a stopped campaign; inspect running workers first")
        worker_scripts = {v[1][0] for v in STAGES}
        for process in psutil.process_iter(["pid", "name", "cmdline"]):
            if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
                continue
            arguments = process.info["cmdline"] or []
            if any(Path(arg).name in worker_scripts for arg in arguments[1:]):
                try:
                    if Path(process.cwd()).resolve() == ROOT.resolve():
                        raise RuntimeError("A campaign worker is still active; do not duplicate it")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        attempt = previous.get("resume_attempt", 0) + 1
        backup = OUT / "repair-v1" / f"status-before-resume-{attempt}.json"
        write(backup, previous)
        status = {
            "status": "running",
            "pid": os.getpid(),
            "resume_attempt": attempt,
            "completed_stages": previous["completed_stages"].copy(),
            "stage_receipts": previous.get("stage_receipts", {}),
            "preserved_detector_sha256": checksum,
            "default_changed": False,
            "final_reserve_opened": False,
            "prior_status_sha256": sha256_file(backup),
        }
        atomic_status(status_path, status)
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        started = time.perf_counter()
        for name, arguments, proof in pending:
            status.update(
                status="running", stage=name, elapsed_seconds=time.perf_counter() - started
            )
            atomic_status(status_path, status)
            log = OUT / "campaign-logs" / f"{name}-resume-{attempt}.log"
            print("RESUMED STAGE", name, flush=True)
            with log.open("x", encoding="utf-8") as stream:
                process = subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "scripts" / arguments[0]), *arguments[1:]],
                    cwd=ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                status["child_pid"] = process.pid
                atomic_status(status_path, status)
                try:
                    code = process.wait()
                    if code:
                        raise RuntimeError(f"Stage {name} failed with exit code {code}; {log}")
                    json.loads((OUT / proof).read_text(encoding="utf-8"))
                    status["stage_receipts"][name] = {
                        "proof": proof,
                        "proof_sha256": sha256_file(OUT / proof),
                    }
                    status["completed_stages"].append(name)
                    atomic_status(status_path, status)
                except BaseException as exc:
                    if process.poll() is None:
                        stop_owned_worker(process)
                    status.update(
                        status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=repr(exc),
                        log=str(log),
                    )
                    status.pop("child_pid", None)
                    atomic_status(status_path, status)
                    raise
        status.update(status="completed", elapsed_seconds=time.perf_counter() - started)
        status.pop("child_pid", None)
        atomic_status(status_path, status)
        print(
            "RESUMED CAMPAIGN COMPLETED; read tracking metrics before selecting a replacement",
            flush=True,
        )


if __name__ == "__main__":
    main()
