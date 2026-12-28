"""Apply the exact runtime ambiguity selector to the frozen offline evidence."""
from pathlib import Path

from probe_precision_plus_detail import grouped

from football_vision.detection.detail_fallback import select_unambiguous_corroborated_detail
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"outputs/experiments/precision-plus-detail-20261026-v1"
OUT=ROOT/"outputs/experiments/precision-plus-detail-unambiguous-v2"


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    results={}
    for name in ("chelsea140","external243"):
        primary_report=read_json(ROOT/f"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/{name}/report.json")
        coco=read_json(Path(primary_report["annotation_file"]))
        full=(ROOT/"outputs/diagnostics/partial-misses-20261026-v1/full-1280/predictions.coco.json"
              if name=="chelsea140" else ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json")
        paths=[Path(primary_report["prediction_file"]),SOURCE/f"{name}.scored-detail.json",full,
               ROOT/f"outputs/experiments/detail-fallback-v2/{name}/witness/predictions.coco.json"]
        primary,detail,support,witness=[grouped(read_json(path)) for path in paths]
        selected=[]
        for im in coco["images"]:
            iid=im["id"]
            selected.extend(select_unambiguous_corroborated_detail(primary[iid],detail[iid],support[iid],
                [p for p in witness[iid] if p["score"]>=.30],allow_detail=True))
        _write_json_atomic(OUT/f"{name}.candidate.json",selected)
        results[name]={"candidate":evaluate_ball_predictions(coco,selected,thresholds=[.01])["best"],
            "new_observations":[p for p in selected if "detail_recovery" in p],
            "annotation_sha256":sha256_file(Path(primary_report["annotation_file"])),
            "inputs":{str(p):sha256_file(p) for p in paths}}
        print(name,{k:results[name]["candidate"][k] for k in ("true_positives","false_positives","false_negatives")},flush=True)
    _write_json_atomic(OUT/"report.json",{"results":results,
        "selector_sha256":sha256_file(ROOT/"src/football_vision/detection/detail_fallback.py"),
        "runtime_adapter_sha256":sha256_file(ROOT/"src/football_vision/detection/corroborated_detail_detector.py"),
        "offline_gate_enabled":True,"field_gate_in_this_screen":False,"test_opened":False,"default_changed":False})


if __name__=="__main__":
    main()
