"""Preserve the failed console attempt and verify an encoding-only repair.

No model, recipe, source snapshot, data split or unsaved optimizer state is changed.
The caller may restart the same frozen fit from its original weights, not resume it.
"""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime

import psutil
from evaluate_hard_player_detector import locked
from expanded_player_detector import write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT

from football_vision.pipeline import sha256_file


def main():
    p = checked()
    locked()
    root = OUT.resolve(strict=True)
    state = json.loads((root / "campaign-status.json").read_text())
    log = root / "logs/fit-02.log"
    text = log.read_text(encoding="cp1257", errors="replace")
    if state["status"] != "failed" or "UnicodeEncodeError" not in text or "cp1257.py" not in text:
        raise ValueError("This repair is only for the verified console encoding failure")
    for process in psutil.process_iter(["name", "cmdline"]):
        command = " ".join(process.info["cmdline"] or [])
        if "python" in (process.info["name"] or "").lower() and any(
            name in command
            for name in [
                "run_focused_player_campaign.py",
                "fit_hard_player_detector.py",
                "evaluate_hard_player_detector.py",
                "verify_focused_player_campaign.py",
            ]
        ):
            raise ValueError("A training, evaluation or verification process still exists")
    if (root / "fit-completed.json").exists():
        raise ValueError("Completed fit cannot be reset")
    if list((root / "training").rglob("*.pth")) or list((root / "training").rglob("*.ckpt")):
        raise ValueError("Saved epoch or trainer state exists; inspect real resume options")
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    smoke = root / "logs/console-utf8-smoke.log"
    code = (
        "import sys; from rich.console import Console; from rich.table import Table; "
        "print('stdout encoding:', sys.stdout.encoding); "
        "t=Table(title='Validation console encoding smoke test'); "
        "t.add_column('status'); t.add_row(chr(0x2713)+chr(0x2192)); "
        "Console(force_terminal=True, legacy_windows=True).print(t)"
    )
    with smoke.open("xb") as stream:
        subprocess.run(
            [sys.executable, "-c", code],
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=True,
            timeout=30,
        )
    rendered = smoke.read_text(encoding="utf-8")
    if (
        "stdout encoding: utf-8" not in rendered
        or chr(0x2713) not in rendered
        or chr(0x2192) not in rendered
    ):
        raise ValueError("Exact redirected Windows console encoding smoke failed")
    names = [
        "training",
        "campaign-status.json",
        "status.json",
        "draws-epoch-01.json",
        "initialization.json",
        "gradient-proof.json",
        "verification-status.json",
    ]
    for optional in ["controller.lock", "actual-draws-epoch-01.json", "learning-curves.json"]:
        if (root / optional).exists():
            names.append(optional)
    sources = [(root / name).resolve(strict=True) for name in names]
    destination = (
        root / "failed-attempts" / ("console-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    )
    if not destination.resolve().is_relative_to(root) or any(
        path == root or not path.is_relative_to(root) for path in sources
    ):
        raise ValueError("Preservation target escapes this exact experiment directory")
    inventory = []
    for source in sources:
        for path in source.rglob("*") if source.is_dir() else [source]:
            if path.is_file():
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Unexpected evidence symlink")
                inventory.append({"path": str(path.relative_to(root)), "sha256": sha256_file(path)})
    destination.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "preserving_console_failure",
        "reason": "Windows cp1257 cannot encode Rich validation-table borders. Failure occurred before first epoch export or full checkpoint.",
        "repair": {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        "console_smoke_sha256": sha256_file(smoke),
        "original_log_sha256": sha256_file(log),
        "restart_from_original_model_not_unsaved_steps": p["initial"],
        "fit_plan_sha256_unchanged": sha256_file(root / "fit-plan.json"),
        "evaluation_plan_sha256_unchanged": sha256_file(root / "evaluation-plan.json"),
        "moved_names": names,
        "inventory": inventory,
        "deleted_files": [],
    }
    write(destination / "repair.json", receipt)
    for source in sources:
        source.rename(destination / source.name)
    for entry in inventory:
        if sha256_file(destination / entry["path"]) != entry["sha256"]:
            raise ValueError("Preserved evidence mismatch")
    receipt["status"] = "console_repair_verified_ready_for_identical_recipe_restart"
    write(destination / "repair.json", receipt, exclusive=False)
    print(
        json.dumps(
            {
                "preserved_at": str(destination),
                "encoding_repair_verified": True,
                "deleted_files": [],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
