"""Launch a reviewed local three-epoch trial and evaluate it; no automatic promotion."""
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import TrainingDashboard, read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/training-experiments/reviewed-duration-3ep-20261026-v1"
CONFIG_ID = "rfdetr-small-reviewed-duration-3ep-v1"


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    config_path = ROOT/f"configs/training/{CONFIG_ID}.json"
    config = read_json(config_path)
    protected = {str(p):sha256_file(p) for p in (config_path,
        ROOT/"scripts/train_rfdetr.py",ROOT/"src/football_vision/training/balanced_sampling.py")}
    state = {"status":"running","stage":"launching","started_at":datetime.now(UTC).isoformat(),
             "protected_inputs":protected,"training_data":"2426 reviewed images, corrected parent labels",
             "new_match_118575_admitted":False,"test_opened":False,"production_changed":False}
    def save():
        state["updated_at"] = datetime.now(UTC).isoformat()
        _write_json_atomic(OUT/"status.json",state)
    def frozen():
        if not all(sha256_file(Path(p))==h for p,h in protected.items()):
            raise ValueError("Training inputs changed during controlled trial")
    save()
    try:
        dashboard = TrainingDashboard(ROOT)
        run = dashboard.start(CONFIG_ID,3)
        launch = read_json(ROOT/f"outputs/training-dashboard/runs/{run['id']}.json")
        state.update(stage="training",run_id=run["id"],launch=launch)
        save()
        print(f"Training launched: {run['id']}",flush=True)
        process = dashboard.children[run["id"]]
        while process.poll() is None:
            time.sleep(20)
        checkpoint_dir = ROOT/launch["output_dir"]
        manifest = read_json(checkpoint_dir/"run-manifest.json")
        if process.returncode != 0 or manifest.get("status") != "completed":
            raise RuntimeError(f"Training failed/interrupted: {manifest.get('error')}")
        frozen()
        checkpoint = checkpoint_dir/"checkpoint_best_total.pth"
        state.update(stage="evaluating",checkpoint_sha256=sha256_file(checkpoint))
        save()
        sources = [
            ("chelsea140",ROOT/config["dataset_dir"],
             ROOT/"outputs/training-experiments/partial-identity-approved-v1-comparison/baseline-0.50/report.json"),
            ("external243",ROOT/"outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset",
             ROOT/"outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/report.json"),
        ]
        results = {}
        for name,dataset,baseline_path in sources:
            baseline = read_json(baseline_path)
            labels = dataset/"valid/_annotations.coco.json"
            if (baseline["model"]["checkpoint_sha256"] != config["initial_checkpoint_sha256"]
                    or baseline["annotation_sha256"] != sha256_file(labels)
                    or baseline["prediction_sha256"] != sha256_file(Path(baseline["prediction_file"]))):
                raise ValueError("Cached baseline identity/labels/predictions differ")
            with (OUT/f"{name}.evaluation.log").open("wb") as log:
                subprocess.run([sys.executable,"scripts/evaluate_ball_detector.py","--config",
                    "configs/ball-hf-full-1280-experimental.json","--checkpoint",str(checkpoint),
                    "--dataset-dir",str(dataset),"--resolution","896","--thresholds","0.5","0.74",
                    "--output-dir",str(OUT/name)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            candidate = read_json(OUT/name/"report.json")
            before = evaluate_ball_predictions(read_json(labels),read_json(Path(baseline["prediction_file"])),
                                                thresholds=[.5,.74])
            results[name] = {"baseline":before,"candidate":candidate,
                            "fixed_050_gate_passed":candidate["threshold_sweep"][0]["true_positives"] > before["threshold_sweep"][0]["true_positives"]
                            and candidate["threshold_sweep"][0]["false_positives"] <= before["threshold_sweep"][0]["false_positives"]}
            _write_json_atomic(OUT/"comparison.json",{"results":results,"production_changed":False,
                "training_data_research_restricted":True,"reused_development_sources":True})
            print(name,{"baseline_050":[before["threshold_sweep"][0][k] for k in ("true_positives","false_positives","false_negatives")],
                        "candidate_050":[candidate["threshold_sweep"][0][k] for k in ("true_positives","false_positives","false_negatives")]},flush=True)
        frozen()
        state.update(status="completed",stage="comparison_complete",
                     strict_dual_gate_passed=all(r["fixed_050_gate_passed"] for r in results.values()))
    except BaseException as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
