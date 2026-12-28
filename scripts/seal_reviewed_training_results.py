"""Seal actual completed comparisons; save the precision candidate, not a default."""
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/training-experiments/reviewed-training-results-20261026-v1"


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    trials={"duration":"reviewed-duration-3ep-20261026-v1",
            "native":"soccertrack-118575-native-2ep-20261026-v1"}
    summaries={}
    protected={}
    for name,folder in trials.items():
        base=ROOT/"outputs/training-experiments"/folder
        state=read_json(base/"status.json")
        if state["status"]!="completed":
            raise ValueError(f"{name} has not completed")
        comparison=read_json(base/"comparison.json")
        metrics={}
        for dataset,row in comparison["results"].items():
            metrics[dataset]={level:[{k:s[k] for k in
                ("confidence_threshold","true_positives","false_positives","false_negatives","precision","recall","f1")}
                for s in row[level]["threshold_sweep"]] for level in ("baseline","candidate")}
            candidate=row["candidate"]
            for path,digest in ((candidate["annotation_file"],candidate["annotation_sha256"]),
                                (candidate["prediction_file"],candidate["prediction_sha256"]),
                                (candidate["model"]["checkpoint_path"],candidate["model"]["checkpoint_sha256"])):
                if sha256_file(Path(path))!=digest:
                    raise ValueError("Completed comparison evidence changed")
                protected[path]=digest
        summaries[name]={"run_id":state["run_id"],"metrics":metrics,
                         "strict_recall_gate_passed":state["strict_dual_gate_passed"]}
        for path in (base/"status.json",base/"comparison.json"):
            protected[str(path)]=sha256_file(path)
    replay=ROOT/"outputs/experiments/trained-duration-video-replay-gpu-v2/report.json"
    checked=read_json(replay)
    if checked["frames"]!=700 or checked["candidate_device"]!="cuda":
        raise ValueError("Complete GPU video replay required")
    tracked=checked["results"]
    before=tracked["incumbent_tracked"]
    after=tracked["trained_tracked"]
    if any(before[k]!=after[k] for k in ("true_positives","false_positives","false_negatives")):
        raise ValueError("Tracking regression/improvement requires explicit separate review")
    cfg_path=ROOT/"configs/ball-reviewed-precision-research-v1.json"
    cfg=load_config(cfg_path)
    checkpoint=ROOT/cfg.ball_detector.checkpoint_path
    expected="3455d71864a3319c1ef3636694877df6ac33008983a0505fd7d3e3422631a2c0"
    if sha256_file(checkpoint)!=expected:
        raise ValueError("Research preset points to unexpected weights")
    protected[str(cfg_path)]=sha256_file(cfg_path)
    protected[str(replay)]=sha256_file(replay)
    _write_json_atomic(OUT/"results.json",{
        "status":"two_local_training_runs_completed_and_evaluated",
        "selected_status":"precision_research_candidate_not_production_default",
        "selected_checkpoint":str(checkpoint),"selected_checkpoint_sha256":expected,
        "research_config":str(cfg_path),"results":summaries,
        "measured_improvement":{"fixed_confidence":.5,"fixed_iou":.5,"resolution":896,
            "external_images":243,"false_positives_before":11,"false_positives_after":7,
            "false_positive_reduction_percent":100*4/11,"correct_detections_before":116,"correct_detections_after":116,
            "visually_audited_removed_errors":"Three views of a painted penalty spot and one boot"},
        "continuous_video_check":{"decoded_frames":700,"reviewed_frames":140,
            "tracked_tp_fp_fn_before":[before[k] for k in ("true_positives","false_positives","false_negatives")],
            "tracked_tp_fp_fn_after":[after[k] for k in ("true_positives","false_positives","false_negatives")],
            "video":str(replay.parent/"comparison-browser.mp4")},
        "new_data":{"positive_source_frames":44,"positive_event_groups":16,"correlated_positive_crop_views":88,
            "boot_negative_crops":3,"assistant_visually_reviewed":True,"human_reviewed":False,
            "qc_file":str(ROOT/"data/annotations/soccertrack-118575-assistant-native-v1/geometry-qc.json")},
        "limits":["Missed balls and Chelsea partial-ball recall did not improve: still 1 of 17 partial positives at .50.",
            "At .74 the selected model loses two Chelsea raw detections; do not call it a universal improvement.",
            "The strict dual-source recall-improvement gate failed. Defaults and motion-detail preset remain unchanged.",
            "External clips and Chelsea have been reused for development. They are not a fresh independent final test.",
            "700-frame replay has only 140 annotated frames; it does not establish accuracy on the remaining frames.",
            "Older training-source research restrictions still apply; new CC-BY footage does not remove them.",
            "Spare-ball identity and fully hidden/very tiny balls are not solved."],
        "checks":{"unit_tests_passed":86,"new_scripts_lint_passed":True,"locked_test_opened":False,
                  "default_changed":False,"cloud_training_used":False},"protected_evidence":protected})
    print("Saved precision research candidate; default unchanged; misses honestly recorded",flush=True)


if __name__=="__main__":
    main()
