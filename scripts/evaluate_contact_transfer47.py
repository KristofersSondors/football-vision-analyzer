"""Fixed initial/final contact-model comparison on a separate47-view probe."""

import subprocess
import sys
from pathlib import Path

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/downloaded-contact-69-transfer47-20261027-v1"
DATA = ROOT / "data/diagnostics/soccertrack-118575-contact-transfer-47-20261027-v1"
TRAINED = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    state = read_json(TRAINED / "status.json")
    assert state["status"] == "completed"
    config_file = Path(state["launch"]["config_file"])
    config = read_json(config_file)
    admitted = read_json(ROOT / config["dataset_dir"] / "train/_annotations.coco.json")
    assert not any(im.get("source_match_id") == "soccertrack-v2-118575" or "118575" in im["file_name"] for im in admitted["images"])
    provenance = read_json(DATA / "provenance.json")
    labels = DATA / "valid/_annotations.coco.json"
    assert sha256_file(labels) == provenance["annotations_sha256"]
    for im in provenance["images"]:
        assert sha256_file(Path(im["source"])) == im["sha256"]
    checkpoints = {"initial": (ROOT / config["initial_checkpoint"], config["initial_checkpoint_sha256"]),
        "candidate": (Path(state["final_checkpoint"]), state["final_checkpoint_sha256"])}
    protected = {str(p): sha256_file(p) for p in (Path(__file__), labels, config_file, TRAINED / "status.json", DATA / "provenance.json")}
    for path, digest in checkpoints.values():
        assert sha256_file(path) == digest
        protected[str(path)] = digest
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected, "thresholds": [.5, .74],
        "resolution": 896, "nms_iou": .3, "matching_iou": .5, "training_admitted": False,
        "final_test_opened": False, "default_changed": False,
        "limits": "Previously assistant-curated native views from another match; not a new engineering-unseen final test.44 positive source frames,3 crop-only negatives,16 positive event groups. No human-reviewed new truth."})
    reports = {}
    for name, (checkpoint, _) in checkpoints.items():
        with (OUT / f"{name}.log").open("wb") as log:
            subprocess.run([sys.executable, "scripts/evaluate_ball_detector.py", "--config",
                "configs/ball-partial-offline-research-v1.json", "--checkpoint", str(checkpoint),
                "--dataset-dir", str(DATA), "--resolution", "896", "--thresholds", ".50", ".74",
                "--output-dir", str(OUT / name)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports[name] = read_json(OUT / name / "report.json")
        print(name, [{k: m[k] for k in ("confidence_threshold", "true_positives", "false_positives", "false_negatives")}
            for m in reports[name]["threshold_sweep"]], flush=True)
    a, b = reports["initial"]["threshold_sweep"], reports["candidate"]["threshold_sweep"]
    nonregression = all(y["true_positives"] >= x["true_positives"] and y["false_positives"] <= x["false_positives"] for x, y in zip(a, b, strict=True))
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "report.json", {"results": reports, "fixed_threshold_nonregression": nonregression,
        "positive_source_frames": 44, "crop_only_negatives": 3, "human_reviewed": False,
        "limits": "Development native-crop transfer diagnostic, not full-video tracking or independent final-test accuracy. Historical discarded experiments used this match; the current69-frame training run excludes it."})


if __name__ == "__main__":
    main()
