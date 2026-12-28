"""Freeze the completed human-review round for a bounded local experiment."""

import argparse
import json
from collections import Counter
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import BallAnnotationReviewStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/annotations/reviewed-200-round-v1"
DATASET = ROOT / "data/processed/football-ball-reviewed-200-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-football-reviewed-200-v1.json"


def write_new(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def main(fresh=False):
    out = ROOT / 'data/annotations/reviewed-fresh-200-round-v1' if fresh else OUT
    dataset = ROOT / 'data/processed/football-ball-reviewed-fresh-200-v1' if fresh else DATASET
    config_path = ROOT / 'configs/training/rfdetr-small-reviewed-fresh-200-v1.json' if fresh else CONFIG
    if out.exists() or dataset.exists() or config_path.exists():
        raise ValueError("Refusing to overwrite an existing experiment")
    registry = json.loads(
        (ROOT / ('data/annotations/reviewed-200-round-v1/training-splits.json' if fresh else
                 'data/annotations/multimatch-hard-crops-v2/training-splits.json')).read_text()
    )
    before_validation = json.dumps(registry["splits"]["valid"], sort_keys=True)
    before_test = json.dumps(registry["splits"]["test"], sort_keys=True)
    summaries = []
    for name in ("france", "soccertrack"):
        batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
        if fresh:
            batch = ROOT / ('data/annotations/ball-fresh-france-100-v1' if name == 'france' else
                            'data/annotations/ball-fresh-soccertrack-100-manual-v2')
        store = BallAnnotationReviewStore(batch)
        with store._transaction():
            session = store.session_payload()
            if session["progress"]["reviewed"] != 100 or not session["progress"]["can_finalize"]:
                raise ValueError(f"{name}: review is incomplete")
            labels = batch / "annotations.reviewed.coco.json"
            _verify_review_export(labels)
            counts = validate_coco_file(labels, task="ball", require_reviewed=True)
            data = json.loads(labels.read_text())
            info = data["info"]
            matching = [
                r
                for r in registry["splits"]["train"]["batches"]
                if r["parent_source_sha256"] == info["parent_source_sha256"]
            ]
            if not matching or {r["source_match_id"] for r in matching} != {
                info["source_match_id"]
            }:
                raise ValueError("New batch must preserve its established training-match identity")
            old_times = []
            for record in matching:
                old = json.loads(
                    (ROOT / record["batch_dir"] / "annotations.reviewed.coco.json").read_text()
                )
                old_times.extend(i["source_timestamp_seconds"] for i in old["images"])
            gap = min(
                abs(i["source_timestamp_seconds"] - t) for i in data["images"] for t in old_times
            )
            if gap < 2:
                raise ValueError("New review overlaps previously trained moments")
            registry["splits"]["train"]["batches"].append(
                {
                    "batch_dir": batch.relative_to(ROOT).as_posix(),
                    **{
                        k: info[k]
                        for k in ("source_sha256", "parent_source_sha256", "source_match_id")
                    },
                    "images": counts["images"],
                    "review_status": "reviewed",
                    "reviewed_annotations": counts["annotations"],
                    "reviewed_negatives": counts["images"] - counts["annotations"],
                }
            )
            summaries.append(
                {
                    "batch": name,
                    "counts": counts,
                    "visibility": dict(Counter(i["ball_visibility"] for i in data["images"])),
                    "labels_sha256": sha256_file(labels),
                    "review_state_sha256": sha256_file(batch / "review-state.json"),
                    "minimum_training_gap_seconds": gap,
                }
            )
    assert before_validation == json.dumps(registry["splits"]["valid"], sort_keys=True)
    assert before_test == json.dumps(registry["splits"]["test"], sort_keys=True)
    out.mkdir(parents=True)
    registry_path = out / "training-splits.json"
    write_new(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, dataset, project_root=ROOT, splits=("train", "valid")
    )
    config = json.loads(
        (ROOT / "configs/training/rfdetr-small-football-multimatch-crops-v2.json").read_text()
    )
    config.update(
        dataset_dir=dataset.relative_to(ROOT).as_posix(),
        split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir="models/checkpoints/rfdetr-small-football-reviewed-200-v1",
    )
    config["experiment"] = {
        "name": "human-reviewed-200-new-moments-v1",
        "hypothesis": "Two newly reviewed temporal bursts sets improve ball detection beyond reusing old labelled moments.",
        "data_policy": "Add 200 original-size human-reviewed frames from existing France and SoccerTrack training matches, including 169 visible balls and 31 non-visible decisions. Retain previous training data. No synthetic coordinates or unreviewed drafts. These are correlated frames, not new independent matches. No new crop amplification in this experiment.",
        "evaluation_policy": "Fixed Chelsea development comparison at confidence 0.74 and IoU 0.5; unchanged validation, locked test not materialized. No automatic deployment. Whole-frame training may underrepresent tiny balls relative to tiled deployment.",
        "budget": "Two local GPU epochs from incumbent v3; no cloud compute or upload.",
    }
    if fresh:
        config['output_dir'] = 'models/checkpoints/rfdetr-small-reviewed-fresh-200-v1'
        config['experiment']['name'] = 'human-reviewed-fresh-200-v1'
        config['experiment']['data_policy'] = (
            'Add the latest 200 human-reviewed France/night frames (163 visible balls, '
            '37 non-visible decisions) to the prior reviewed training set. '
            'Correlated bursts are not independent matches. Preserve validation and locked test. '
            'No unreviewed boxes or external data. Resolution held at 896 to isolate new-data effect.'
        )
    write_new(config_path, config)
    report = {
        "human_review_complete": True,
        "new_frames": 200,
        "batches": summaries,
        "test_data_read": False,
        "config": str(config_path),
        "splits": {
            s: {k: manifest["splits"][s][k] for k in ("images", "annotations", "negative_images")}
            for s in manifest["materialized_splits"]
        },
    }
    write_new(out / "preparation-report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh', action='store_true', help='Prepare the latest France/night review round')
    main(parser.parse_args().fresh)
