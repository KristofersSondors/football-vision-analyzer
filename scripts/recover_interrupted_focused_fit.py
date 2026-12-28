"""Preserve an interrupted first-epoch attempt before restarting its frozen recipe.

This is deliberately not a training resume: no saved epoch exists in this case.
All moved targets must resolve beneath this experiment; no original data is moved.
"""

import json
from datetime import UTC, datetime

import psutil
from evaluate_hard_player_detector import locked
from expanded_player_detector import write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT

from football_vision.pipeline import sha256_file


def main():
    checked()
    locked()
    root = OUT.resolve(strict=True)
    record = json.loads((root / "campaign-status.json").read_text())
    pid_values = [record["controller_pid"], *[s["pid"] for s in record["stages"]]]
    if any(psutil.pid_exists(pid) for pid in pid_values):
        raise ValueError("Recorded attempt process still exists; inspect before recovery")
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if "python" not in (process.info["name"] or "").lower():
            continue
        command = " ".join(process.info["cmdline"] or [])
        if any(
            script in command
            for script in [
                "run_focused_player_campaign.py",
                "fit_hard_player_detector.py",
                "evaluate_hard_player_detector.py",
            ]
        ):
            raise ValueError("Another focused campaign process exists")
    if (root / "fit-completed.json").exists() or list((root / "training").rglob("*.pth")):
        raise ValueError("An epoch export exists; do not discard a resumable/completed fit")
    if list((root / "training").rglob("*.ckpt")):
        raise ValueError("A full trainer checkpoint exists; inspect resume options")
    names = [
        "training",
        "controller.lock",
        "campaign-status.json",
        "status.json",
        "draws-epoch-01.json",
        "initialization.json",
        "gradient-proof.json",
    ]
    destination = root / "interrupted-attempts" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not destination.resolve().is_relative_to(root):
        raise ValueError("Archive destination escapes experiment")
    sources = [(root / name).resolve(strict=True) for name in names]
    if any(not path.is_relative_to(root) or path == root for path in sources):
        raise ValueError("Archive source escapes experiment")
    inventory = []
    for source in sources:
        files = source.rglob("*") if source.is_dir() else [source]
        for path in files:
            if path.is_file():
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Unexpected archive symlink")
                inventory.append({"path": str(path.relative_to(root)), "sha256": sha256_file(path)})
    destination.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "preserving_interrupted_attempt",
        "archived_utc": datetime.now(UTC).isoformat(),
        "reason": "Recorded processes absent; stopped at epoch 1 batch 151; no saved epoch or trainer checkpoint.",
        "restart_from": checked()["initial"],
        "same_frozen_data_and_recipe": True,
        "deleted_files": [],
        "moved_names": names,
        "inventory": inventory,
        "original_fit_log": "logs/fit-01.log",
        "original_fit_log_sha256": sha256_file(root / "logs/fit-01.log"),
    }
    write(destination / "recovery.json", receipt)
    for source in sources:
        source.rename(destination / source.name)
    for entry in inventory:
        if sha256_file(destination / entry["path"]) != entry["sha256"]:
            raise ValueError("Preserved evidence differs from original")
    receipt["status"] = "preserved_ready_for_identical_restart"
    write(destination / "recovery.json", receipt, exclusive=False)
    print(json.dumps({"preserved_at": str(destination), "deleted_files": []}), flush=True)


if __name__ == "__main__":
    main()
