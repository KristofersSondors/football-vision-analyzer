"""Train the bounded contact experiment, then score every epoch snapshot."""
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import TrainingDashboard, read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/training-experiments/contact-focus-20261026-v1"
CONFIG_ID="rfdetr-small-contact-focus-3ep-v1"


def main():
    if (OUT/"status.json").exists():
        raise FileExistsError("Do not launch duplicate training")
    cfg_path=ROOT/f"configs/training/{CONFIG_ID}.json"
    cfg=read_json(cfg_path)
    protected={str(p):sha256_file(p) for p in (cfg_path,OUT/"sampling-plan.json",
        ROOT/"scripts/train_rfdetr.py",ROOT/"src/football_vision/training/balanced_sampling.py")}
    state={"status":"running","stage":"launching","started_at":datetime.now(UTC).isoformat(),
           "protected_inputs":protected,"test_opened":False,"production_changed":False}
    def save():
        state["updated_at"]=datetime.now(UTC).isoformat()
        _write_json_atomic(OUT/"status.json",state)
    save()
    try:
        dashboard=TrainingDashboard(ROOT)
        run=dashboard.start(CONFIG_ID,3)
        launch=read_json(ROOT/f"outputs/training-dashboard/runs/{run['id']}.json")
        state.update(stage="training",run_id=run["id"],launch=launch)
        save()
        print(f"Contact-focused training launched: {run['id']}",flush=True)
        process=dashboard.children[run["id"]]
        while process.poll() is None:
            time.sleep(20)
        folder=ROOT/launch["output_dir"]
        if process.returncode!=0 or read_json(folder/"run-manifest.json").get("status")!="completed":
            raise RuntimeError("Contact training did not complete")
        from football_vision.training.checkpoint_export import export_epoch_weights
        state.update(stage="evaluating_all_epochs")
        save()
        comparisons={}
        for epoch in range(3):
            source=folder/f"checkpoint_{epoch}.ckpt"
            exported=OUT/f"epoch-{epoch+1}.pth"
            export_epoch_weights(source,ROOT/cfg["initial_checkpoint"],exported,
                                 expected_template_sha256=cfg["initial_checkpoint_sha256"])
            results={}
            for name,dataset in (("chelsea140",ROOT/cfg["dataset_dir"]),
                ("external243",ROOT/"outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset")):
                baseline=read_json(ROOT/f"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/{name}/report.json")
                labels=dataset/"valid/_annotations.coco.json"
                if (baseline["model"]["checkpoint_sha256"]!=cfg["initial_checkpoint_sha256"]
                        or baseline["annotation_sha256"]!=sha256_file(labels)
                        or baseline["prediction_sha256"]!=sha256_file(Path(baseline["prediction_file"]))):
                    raise ValueError("Starting checkpoint baseline evidence differs")
                evaluation=OUT/f"epoch-{epoch+1}"/name
                with (OUT/f"epoch-{epoch+1}-{name}.log").open("wb") as log:
                    subprocess.run([sys.executable,"scripts/evaluate_ball_detector.py","--config",
                        "configs/ball-hf-full-1280-experimental.json","--checkpoint",str(exported),
                        "--dataset-dir",str(dataset),"--resolution","896","--thresholds",".50",".74",
                        "--output-dir",str(evaluation)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                candidate=read_json(evaluation/"report.json")
                before=evaluate_ball_predictions(read_json(labels),read_json(Path(baseline["prediction_file"])),thresholds=[.5,.74])
                results[name]={"baseline":before,"candidate":candidate}
                a,b=before["threshold_sweep"][0],candidate["threshold_sweep"][0]
                print(f"Epoch {epoch+1} {name}",{"before":[a[k] for k in ("true_positives","false_positives","false_negatives")],
                    "after":[b[k] for k in ("true_positives","false_positives","false_negatives")]},flush=True)
            ch=results["chelsea140"]["candidate"]["threshold_sweep"][0]
            ex=results["external243"]["candidate"]["threshold_sweep"][0]
            gate=ch["true_positives"]>=112 and ch["false_positives"]==0 and ex["true_positives"]>=116 and ex["false_positives"]<=7 and ch["recall_by_ball_visibility"]["visible_partial"]["true_positives"]>1
            comparisons[f"epoch-{epoch+1}"]={"checkpoint":str(exported),"checkpoint_sha256":sha256_file(exported),
                "results":results,"partial_recall_and_precision_gate_passed":gate}
            _write_json_atomic(OUT/"comparison.json",comparisons)
        if any(sha256_file(Path(path))!=digest for path,digest in protected.items()):
            raise ValueError("Protected experiment input changed")
        state.update(status="completed",stage="all_epoch_comparisons_complete",
                     passing_epochs=[e for e,r in comparisons.items() if r["partial_recall_and_precision_gate_passed"]])
    except BaseException as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__=="__main__":
    main()
