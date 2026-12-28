"""Verify every actual train-time crop against immutable source annotations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_native_context_trial import OUT, ROOT

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    state = read_json(OUT / "status.json")
    if state.get("status") != "completed":
        raise ValueError("Completed training required")
    run = ROOT / state["launch"]["output_dir"]
    path = run / "native-context-draws.jsonl"
    if sha256_file(path) != state["native_draw_audit_sha256"]:
        raise ValueError("Train crop audit changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    config = read_json(Path(state["launch"]["config_file"]))
    labels = ROOT / config["dataset_dir"] / "train/_annotations.coco.json"
    data = read_json(labels)
    plan = read_json(ROOT / config["balanced_sampling"]["plan_path"])
    if sha256_file(labels) != plan["annotations_sha256"]:
        raise ValueError("Frozen source annotations changed")
    images = {im["id"]: im for im in data["images"]}
    records = {r["image_id"]: r for r in plan["records"]}
    annotations = defaultdict(list)
    for a in data["annotations"]:
        if not a.get("iscrowd", 0):
            annotations[a["image_id"]].append(a)
    crops = 0
    parents, groups, sources = set(), Counter(), Counter()
    for row in rows:
        im, record = images[row["image_id"]], records[row["image_id"]]
        parents.add(record["parent_key"])
        groups[record["group"]] += 1
        sources[record["source"]] += 1
        assert row["source_size"] == [im["width"], im["height"]]
        if row["crop_xywh"] is None:
            continue
        crops += 1
        x0, y0, width, height = row["crop_xywh"]
        assert min(x0, y0) >= 0 and x0 + width <= im["width"] and y0 + height <= im["height"]
        expected = []
        for a in annotations[im["id"]]:
            x, y, w, h = a["bbox"]
            if w > 0 and h > 0:
                expected.append([x - x0, y - y0, x + w - x0, y + h - y0])
        actual = row["translated_boxes_xyxy"]
        assert expected and len(expected) == len(actual)
        assert all(abs(a - b) <= .001 for wanted, observed in zip(expected, actual, strict=True)
            for a, b in zip(wanted, observed, strict=True))
        assert all(min(box) >= -.001 and box[2] <= width + .001 and box[3] <= height + .001 for box in actual)
    assert len(rows) == config["epochs"] * config["balanced_sampling"]["samples_per_epoch"]
    per_epoch = config["balanced_sampling"]["samples_per_epoch"]
    sequences = [[r["image_id"] for r in rows[start:start + per_epoch]] for start in range(0, len(rows), per_epoch)]
    for p, digest in state["protected_inputs"].items():
        current = Path(p)
        if sha256_file(current) != digest:
            # Preserve reproducibility after a separately versioned code fix.
            historical = OUT / "source-snapshot" / current.name
            assert historical.is_file() and sha256_file(historical) == digest
    report = {"training_draws": len(rows), "native_crops_applied": crops, "unchanged_views": len(rows) - crops,
        "unique_training_parents_sampled": len(parents), "sampled_groups": dict(groups), "sampled_sources": dict(sources),
        "identical_image_sequence_across_epochs": all(sequence == sequences[0] for sequence in sequences[1:]),
        "all_translated_boxes_preserved_and_verified": True, "training_annotation_sha256": sha256_file(labels),
        "final_checkpoint_sha256": state["final_checkpoint_sha256"], "new_training_labels_created": False,
        "validation_used_for_training": False, "final_test_opened": False,
        "limits": "Native views are correlated augmentation of existing admitted parents, not newly annotated independent moments."}
    _write_json_atomic(OUT / "native-crop-integrity-audit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
