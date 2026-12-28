"""Execute three approved matched local trials sequentially and compare; never deploy."""
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from train_compare_ball_candidate import compare_reports

from football_vision.training.dashboard import TrainingDashboard, read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
ROUND=ROOT/"data/annotations/balanced-hard-100-approved-v1"
REVIEW=ROOT/"data/annotations/balanced-hard-ball-crops-review-100-v1"
OUT=ROOT/"outputs/training-experiments/balanced-hard-100-matched-v1"
PIPELINE=ROOT/"configs/ball-hf-full-1280-experimental.json"
INCUMBENT=ROOT/"outputs/training-experiments/partial-identity-approved-v1-comparison"


def main():
    preparation=json.loads((ROUND/"preparation-report.json").read_text())
    if preparation["status"]!="ready_not_started" or not preparation["identical_balanced_parent_weights"]:
        raise ValueError("Matched data are not verified and ready")
    OUT.mkdir(parents=True,exist_ok=False)
    protected={str(REVIEW/"review-state.json"):preparation["review_state_sha256"],
               str(REVIEW/"annotations.reviewed.coco.json"):preparation["review_labels_sha256"]}
    for spec in preparation["configs"]:
        protected[str(ROOT/f"configs/training/{spec['config_id']}.json")]=spec["config_sha256"]
    for file in (PIPELINE,ROOT/"scripts/train_rfdetr.py",ROOT/"src/football_vision/training/balanced_sampling.py"):
        protected[str(file)]=sha256_file(file)
    state={"status":"running","phase":"preflight","started_at":datetime.now(UTC).isoformat(),
           "production_model_changed":False,"test_opened":False,"runs":[],"protected_sha256":protected}
    dashboard=TrainingDashboard(ROOT)
    reports={}

    def save():
        state["updated_at"]=datetime.now(UTC).isoformat()
        _write_json_atomic(OUT/"status.json",state)

    def frozen():
        for file,digest in protected.items():
            if sha256_file(Path(file))!=digest:
                raise ValueError(f"Approved experiment input changed: {file}")

    def command(phase,args):
        frozen()
        state["phase"]=phase
        save()
        with (OUT/f"{phase}.log").open("wb") as log:
            subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

    save()
    try:
        for spec in preparation["configs"]:
            frozen()
            config_path=ROOT/f"configs/training/{spec['config_id']}.json"
            config=json.loads(config_path.read_text())
            run=dashboard.start(spec["config_id"],1)
            launch=read_json(ROOT/f"outputs/training-dashboard/runs/{run['id']}.json")
            output=ROOT/launch["output_dir"]
            item={"arm":spec["arm"],"id":run["id"],"status":"training","output_dir":str(output)}
            state["runs"].append(item)
            state["phase"]=f"training-{spec['arm']}"
            save()
            process=dashboard.children[run["id"]]
            deadline=time.monotonic()+8*3600
            while process.poll() is None:
                if time.monotonic()>deadline:
                    raise TimeoutError("Trial deadline exceeded; no further trials started")
                time.sleep(20)
            manifest=read_json(output/"run-manifest.json")
            if process.returncode!=0 or manifest.get("status")!="completed":
                raise RuntimeError(f"{spec['arm']} failed; remaining arms are not started: {manifest.get('error')}")
            item["status"]="evaluating"
            frozen()
            command(f"integrity-{spec['arm']}",["scripts/train_rfdetr.py","--config",launch["config_file"],"--validate-only"])
            checkpoint=output/"checkpoint_best_total.pth"
            checkpoint_sha=sha256_file(checkpoint)
            reports[spec["arm"]]={}
            for threshold in (.5,.74):
                phase=f"evaluate-{spec['arm']}-{threshold:.2f}"
                command(phase,["scripts/evaluate_ball_detector.py","--config",str(PIPELINE),
                    "--dataset-dir",config["dataset_dir"],"--checkpoint",str(checkpoint),
                    "--resolution","896","--thresholds",str(threshold),"--iou-threshold","0.5",
                    "--split","valid","--output-dir",str(OUT/phase)])
                report=read_json(OUT/phase/"report.json")
                incumbent=read_json(INCUMBENT/f"baseline-{threshold:.2f}/report.json")
                if incumbent["model"]["checkpoint_sha256"]!=config["initial_checkpoint_sha256"]:
                    raise ValueError("Cached incumbent does not match the starting checkpoint")
                reports[spec["arm"]][str(threshold)]=report
                _write_json_atomic(OUT/f"incumbent-vs-{spec['arm']}-{threshold:.2f}.json",compare_reports(incumbent,report))
            if sha256_file(checkpoint)!=checkpoint_sha:
                raise ValueError("Checkpoint changed during evaluation")
            item.update(status="completed",checkpoint_sha256=checkpoint_sha)
            save()
        comparisons={}
        for threshold in ("0.5","0.74"):
            comparisons[threshold]={
                "balancing_effect":compare_reports(reports["uniform_full"][threshold],reports["balanced_full"][threshold]),
                "crop_view_effect":compare_reports(reports["balanced_full"][threshold],reports["balanced_crop"][threshold]),
                "partial_matches":{arm:values[threshold]["best"]["recall_by_ball_visibility"]["visible_partial"] for arm,values in reports.items()},
            }
        frozen()
        _write_json_atomic(OUT/"comparison.json",{"fixed_threshold_comparisons":comparisons,
            "production_model_changed":False,"test_opened":False,
            "limitations":"Three single-seed local trials on repeatedly used development validation. Crops are correlated training views. No independent-match or spare-role improvement claim."})
        state.update(status="completed",phase="matched_comparison_complete")
    except BaseException as exc:
        state.update(status="failed",error=str(exc))
        raise
    finally:
        save()


if __name__=="__main__":
    main()
