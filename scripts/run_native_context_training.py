"""Supervise the two-epoch local trial and export the predeclared final epoch."""

import time
from datetime import UTC, datetime
from pathlib import Path

from prepare_native_context_trial import CONFIG_ID, OUT, ROOT

from football_vision.training.dashboard import TrainingDashboard, read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    if (OUT / "status.json").exists():
        raise ValueError("Do not launch duplicate native training")
    config_file = ROOT / f"configs/training/{CONFIG_ID}.json"
    config = read_json(config_file)
    protected = {str(p): sha256_file(p) for p in (config_file, ROOT / config["balanced_sampling"]["plan_path"],
        ROOT / "scripts/train_rfdetr.py", ROOT / "src/football_vision/training/native_context.py",
        ROOT / "src/football_vision/training/balanced_sampling.py")}
    state = {"status": "running", "stage": "launching", "started_at": datetime.now(UTC).isoformat(),
        "protected_inputs": protected, "production_changed": False, "final_test_opened": False}
    _write_json_atomic(OUT / "status.json", state)
    try:
        dashboard = TrainingDashboard(ROOT)
        run = dashboard.start(CONFIG_ID, 2)
        launch = read_json(ROOT / f"outputs/training-dashboard/runs/{run['id']}.json")
        state.update(stage="training", launch=launch, run_id=run["id"])
        _write_json_atomic(OUT / "status.json", state)
        print("Native context training launched", run["id"], flush=True)
        process = dashboard.children[run["id"]]
        while process.poll() is None:
            time.sleep(15)
        folder = ROOT / launch["output_dir"]
        if process.returncode != 0 or read_json(folder / "run-manifest.json").get("status") != "completed":
            raise RuntimeError("Native context training did not complete")
        from football_vision.training.checkpoint_export import export_epoch_weights

        final = OUT / "final-epoch-2.pth"
        export_epoch_weights(folder / "checkpoint_1.ckpt", ROOT / config["initial_checkpoint"], final,
            expected_template_sha256=config["initial_checkpoint_sha256"])
        assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
        state.update(status="completed", stage="final_epoch_ready_for_independent_checks",
            final_checkpoint=str(final), final_checkpoint_sha256=sha256_file(final),
            native_draw_audit_sha256=sha256_file(folder / "native-context-draws.jsonl"))
        print("Fixed final epoch ready", final, flush=True)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["updated_at"] = datetime.now(UTC).isoformat()
        _write_json_atomic(OUT / "status.json", state)


if __name__ == "__main__":
    main()
