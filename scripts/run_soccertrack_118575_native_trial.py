"""Run the approved native-crop follow-up only if the duration trial falls short."""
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
PREVIOUS=ROOT/"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/status.json"
OUT=ROOT/"outputs/training-experiments/soccertrack-118575-native-2ep-20261026-v1"
CONFIG_ID="rfdetr-small-soccertrack-118575-native-2ep-v1"


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    state={"status":"waiting","stage":"waiting_for_duration_comparison",
           "created_at":datetime.now(UTC).isoformat(),"new_match_admitted":True,
           "human_reviewed_new_data":False,"assistant_visually_reviewed":True,
           "test_opened":False,"production_changed":False}
    def save():
        state["updated_at"]=datetime.now(UTC).isoformat()
        _write_json_atomic(OUT/"status.json",state)
    save()
    try:
        deadline=time.monotonic()+7200
        while True:
            prev=read_json(PREVIOUS)
            if prev["status"]=="failed":
                raise RuntimeError("Previous trial failed; inspect it instead of overlapping jobs")
            if prev["status"]=="completed":
                break
            if time.monotonic()>deadline:
                raise TimeoutError("Previous comparison did not finish")
            time.sleep(20)
        if prev.get("strict_dual_gate_passed"):
            state.update(status="not_needed",stage="duration_trial_passed_fixed_comparison")
            save()
            print("Duration trial passed; native data stays ready, no further training launched",flush=True)
            return
        cfg_path=ROOT/f"configs/training/{CONFIG_ID}.json"
        cfg=read_json(cfg_path)
        qc_path=ROOT/cfg["experiment"]["qc_path"]
        if sha256_file(qc_path)!=cfg["experiment"]["qc_sha256"]:
            raise ValueError("Visual QC changed")
        qc=read_json(qc_path)
        protected={str(cfg_path):sha256_file(cfg_path),str(qc_path):sha256_file(qc_path)}
        for path,digest in qc["label_sha256"].items():
            if sha256_file(Path(path))!=digest:
                raise ValueError("Reviewed native labels changed")
            protected[path]=digest
        for path,digest in qc["visual_sheets"].items():
            if sha256_file(Path(path))!=digest:
                raise ValueError("Native visual sheet changed")
        evidence=qc_path.parent/"assistant-review-evidence.json"
        if sha256_file(evidence)!=qc["evidence_sha256"]:
            raise ValueError("Visual evidence changed")
        for item in read_json(evidence)["examples"]:
            file=qc_path.parent/f"half-{item['half']}/images"/item["file_name"]
            if sha256_file(file)!=item["image_sha256"]:
                raise ValueError("Inspected pixels changed")
        protected[str(evidence)]=sha256_file(evidence)
        state.update(status="running",stage="launching",protected_inputs=protected,
                     train_images=2517,old_images=2426,new_positive_frames=44,
                     new_positive_event_groups=16,new_correlated_views=88,new_boot_negatives=3)
        save()
        dashboard=TrainingDashboard(ROOT)
        run=dashboard.start(CONFIG_ID,2)
        launch=read_json(ROOT/f"outputs/training-dashboard/runs/{run['id']}.json")
        state.update(stage="training",run_id=run["id"],launch=launch)
        save()
        print(f"Native follow-up launched: {run['id']}",flush=True)
        process=dashboard.children[run["id"]]
        while process.poll() is None:
            time.sleep(20)
        folder=ROOT/launch["output_dir"]
        if process.returncode!=0 or read_json(folder/"run-manifest.json").get("status")!="completed":
            raise RuntimeError("Native training did not complete successfully")
        checkpoint=folder/"checkpoint_best_total.pth"
        state.update(stage="evaluating",checkpoint_sha256=sha256_file(checkpoint))
        save()
        results={}
        sources=[("chelsea140",ROOT/cfg["dataset_dir"],
                  ROOT/"outputs/training-experiments/partial-identity-approved-v1-comparison/baseline-0.50/report.json"),
                 ("external243",ROOT/"outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset",
                  ROOT/"outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/report.json")]
        for name,dataset,baseline_path in sources:
            baseline=read_json(baseline_path)
            labels=dataset/"valid/_annotations.coco.json"
            predictions=Path(baseline["prediction_file"])
            if (baseline["model"]["checkpoint_sha256"]!=cfg["initial_checkpoint_sha256"]
                    or baseline["annotation_sha256"]!=sha256_file(labels)
                    or baseline["prediction_sha256"]!=sha256_file(predictions)):
                raise ValueError("Cached baseline differs from declared checkpoint or data")
            with (OUT/f"{name}.evaluation.log").open("wb") as log:
                subprocess.run([sys.executable,"scripts/evaluate_ball_detector.py","--config",
                    "configs/ball-hf-full-1280-experimental.json","--checkpoint",str(checkpoint),
                    "--dataset-dir",str(dataset),"--resolution","896","--thresholds","0.5","0.74",
                    "--output-dir",str(OUT/name)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            candidate=read_json(OUT/name/"report.json")
            before=evaluate_ball_predictions(read_json(labels),read_json(predictions),thresholds=[.5,.74])
            a,b=before["threshold_sweep"][0],candidate["threshold_sweep"][0]
            results[name]={"baseline":before,"candidate":candidate,
                           "fixed_050_gate_passed":b["true_positives"]>a["true_positives"]
                           and b["false_positives"]<=a["false_positives"]}
            _write_json_atomic(OUT/"comparison.json",{"results":results,"production_changed":False,
                "training_data_research_restricted":True,"reused_development_sources":True})
            print(name,{"baseline_050":[a[k] for k in ("true_positives","false_positives","false_negatives")],
                        "candidate_050":[b[k] for k in ("true_positives","false_positives","false_negatives")]},flush=True)
        if not all(sha256_file(Path(p))==h for p,h in protected.items()):
            raise ValueError("Approved experiment inputs changed")
        state.update(status="completed",stage="comparison_complete",
                     strict_dual_gate_passed=all(r["fixed_050_gate_passed"] for r in results.values()))
    except BaseException as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__=="__main__":
    main()
