"""One-shot local post-training comparison; never retrain, deploy, or open test."""
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
from train_compare_ball_candidate import compare_reports

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
RUN = "dashboard-20261022-124301-f1eddb"
OUT = ROOT / "outputs/training-experiments/partial-identity-approved-v1-comparison"
PIPELINE = ROOT / "configs/ball-hf-full-1280-experimental.json"


def training_phase(manifest, alive):
    status = manifest.get("status")
    if status == "completed":
        return "completed"
    if status in {"failed", "interrupted"} or not alive:
        raise RuntimeError("Training did not complete successfully; no comparison or promotion")
    return "waiting_for_training"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    launch = json.loads((ROOT / f"outputs/training-dashboard/runs/{RUN}.json").read_text())
    config_path = Path(launch["config_file"])
    config = json.loads(config_path.read_text())
    checkpoint_dir = ROOT / config["output_dir"]
    manifest_path = checkpoint_dir / "run-manifest.json"
    if config.get("run_test") or checkpoint_dir.name != RUN:
        raise ValueError("Unexpected run or locked-test request")
    state = {"status":"running","phase":"waiting_for_training","run_id":RUN,
             "started_at":datetime.now(UTC).isoformat(),"production_model_changed":False,
             "config_sha256":sha256_file(config_path),"pipeline_sha256":sha256_file(PIPELINE),
             "fixed_thresholds":[0.5,0.74],"primary_threshold":0.5,
             "iou_threshold":0.5,"resolution":config["resolution"],
             "note":"One-shot comparison of a training candidate, not a recurring monitor. No cloud, test-set access, automatic retraining or promotion."}

    def save():
        state["updated_at"] = datetime.now(UTC).isoformat()
        _write_json_atomic(OUT / "status.json",state)

    def frozen():
        if sha256_file(config_path) != state["config_sha256"] or sha256_file(PIPELINE) != state["pipeline_sha256"]:
            raise ValueError("Experiment settings changed")

    def step(phase, args):
        frozen()
        state["phase"] = phase
        save()
        with (OUT / f"{phase}.log").open("wb") as log:
            subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

    save()
    try:
        deadline = time.monotonic()+8*3600
        try:
            process = psutil.Process(launch["pid"])
            created = process.create_time()
        except psutil.NoSuchProcess:
            process, created = None, None
        while True:
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            try:
                alive = process is not None and process.is_running() and process.create_time() == created
            except psutil.Error:
                alive = False
            if training_phase(manifest,alive) == "completed":
                if Path(manifest.get("config_file","")).resolve() != config_path.resolve():
                    raise ValueError("Training manifest belongs to another configuration")
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Training comparison deadline exceeded; training left untouched")
            time.sleep(20)
        step("post-training-integrity",["scripts/train_rfdetr.py","--config",str(config_path),"--validate-only"])
        candidate = checkpoint_dir / "checkpoint_best_total.pth"
        baseline = ROOT / config["initial_checkpoint"]
        if sha256_file(baseline) != config["initial_checkpoint_sha256"]:
            raise ValueError("Starting checkpoint changed")
        candidate_sha = sha256_file(candidate)
        results = {}
        for threshold in (0.5,0.74):
            reports = {}
            for name, checkpoint in (("baseline",baseline),("candidate",candidate)):
                phase = f"{name}-{threshold:.2f}"
                step(phase,["scripts/evaluate_ball_detector.py","--config",str(PIPELINE),
                    "--dataset-dir",config["dataset_dir"],"--checkpoint",str(checkpoint),
                    "--resolution",str(config["resolution"]),"--thresholds",str(threshold),
                    "--iou-threshold","0.5","--split","valid","--output-dir",str(OUT/phase)])
                reports[name] = json.loads((OUT/phase/"report.json").read_text())
            results[str(threshold)] = compare_reports(reports["baseline"],reports["candidate"])
        frozen()
        if sha256_file(candidate) != candidate_sha:
            raise ValueError("Candidate checkpoint changed during comparison")
        _write_json_atomic(OUT/"comparison.json",{
            "run_id":RUN,"baseline_sha256":config["initial_checkpoint_sha256"],
            "candidate_sha256":candidate_sha,"fixed_threshold_results":results,
            "primary_gate_passed":results["0.5"]["passes_fixed_threshold_gate"],
            "production_model_changed":False,
            "limitations":"Chelsea is reused development validation. This detector-only experiment does not demonstrate spare-role learning or generalization to unseen matches.",
        })
        state.update(status="completed",phase="comparison_complete")
    except BaseException as exc:
        state.update(status="failed",error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
