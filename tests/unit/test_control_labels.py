import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from football_vision.training.control_labels import (
    digest,
    prepare_control_batch,
    select_training_controls,
)
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export


def controls():
    human = {"action":"select","bbox":[20,30,8,8]}
    ai = {**human,"author":"assistant"}
    return {"width":160,"height":90,"revision":3,
            "events":{"2":human,"3":ai},"reviews":{"assistant:3":"okay"},
            "history":[{"frame":2,"after":human},{"frame":3,"after":ai},
                       {"queue_id":"assistant:3","after":"okay"}]}


def test_only_exact_human_or_current_approved_ai_boxes_promoted():
    state = controls()
    state["reviews"]["4:8"] = "okay"  # No propagation from interval acceptance.
    selected, withheld = select_training_controls(state)
    assert [x["frame"] for x in selected] == [2,3]
    assert not withheld
    assert selected[1]["review_source"] == "human_approved_assistant_control"


@pytest.mark.parametrize("fault", ["unapproved", "stale", "conflicting_flag", "history_mismatch"])
def test_ai_approval_safeguards(fault):
    state = controls()
    if fault == "unapproved":
        state["reviews"]["assistant:3"] = "needs_label"
    elif fault == "stale":
        state["history"].append({"frame":3,"after":state["events"]["3"]})
    elif fault == "conflicting_flag":
        state["history"].append({"queue_id":"3:5","after":"needs_label"})
    else:
        state["events"]["3"] = {**state["events"]["3"],"bbox":[25,30,8,8]}
    selected, withheld = select_training_controls(state)
    assert [x["frame"] for x in selected] == [2]
    assert withheld[0]["frame"] == 3


def test_flags_do_not_invent_negatives_or_invalidate_exact_human_correction():
    state = controls()
    lost = {"action":"lost","bbox":None}
    state["events"]["4"] = lost
    state["history"].extend([{"frame":4,"after":lost},{"queue_id":"2:2","after":"needs_label"}])
    selected, withheld = select_training_controls(state)
    assert len(selected) == 2
    assert withheld[0]["reason"] == "lost_control_is_not_a_negative_annotation"


@pytest.fixture
def batch_inputs(tmp_path,sample_video):
    source_hash = digest(sample_video)
    state = {**controls(),"schema_version":"1.0","kind":"active-ball-controls",
             "source_video":str(sample_video),"source_sha256":source_hash}
    control_path = tmp_path / "controls.json"
    control_path.write_text(json.dumps(state))
    lineage = {"sample":{"sha256":source_hash,"frames":12,"fps":10,"width":160,"height":90},
               "parent_source":{"video":str(sample_video),"sha256":source_hash,
                                "interval_start_seconds":0,"interval_end_seconds":1.2}}
    lineage_path = tmp_path / "lineage.json"
    lineage_path.write_text(json.dumps(lineage))
    splits = {}
    for index,split in enumerate(("train","valid","test")):
        sha = source_hash if split == "train" else str(index)*64
        record = {"batch_dir":f"{split}-batch","source_sha256":sha,
                  "parent_source_sha256":sha,"source_match_id":f"{split}-match"}
        splits[split] = {"batches":[record]}
        if split == "test":
            splits[split]["locked"] = True
            continue  # Test batch intentionally absent; exporter must never open it.
        folder = tmp_path / record["batch_dir"]
        (folder / "images").mkdir(parents=True)
        cv2.imwrite(str(folder / "images/existing.jpg"), np.full((90,160,3),index*50,dtype=np.uint8))
        (folder / "annotations.reviewed.coco.json").write_text(json.dumps({
            "images":[{"file_name":"existing.jpg","source_timestamp_seconds":1.0}]}))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({"schema_version":"2.0","annotation_task":"ball","splits":splits}))
    return control_path,lineage_path,registry_path,tmp_path / "new-batch",tmp_path


def test_export_positive_batch_preserves_inputs_and_omits_test(batch_inputs):
    controls_path,lineage,registry,output,root = batch_inputs
    before = digest(controls_path),digest(registry)
    report = prepare_control_batch(controls_path,lineage,registry,output,project_root=root)
    assert report["images"] == report["annotations"] == 2
    assert report["negative_images"] == 0
    assert not report["locked_test_opened"]
    assert (digest(controls_path),digest(registry)) == before
    coco = json.loads((output / "annotations.reviewed.coco.json").read_text())
    assert all(i["ball_visibility"] == "visible_unspecified" for i in coco["images"])
    assert validate_coco_file(output / "annotations.reviewed.coco.json",task="ball")["ball"] == 2
    _verify_review_export(output / "annotations.reviewed.coco.json")
    assert len(json.loads((output / "training-splits.json").read_text())["splits"]["train"]["batches"]) == 2
    assert json.loads((output / "training-splits.json").read_text())["splits"]["train"]["batches"][-1]["batch_dir"] == "new-batch"
    with pytest.raises(ValueError,match="new directory"):
        prepare_control_batch(controls_path,lineage,registry,output,project_root=root)
    changed = json.loads(controls_path.read_text())
    changed["revision"] += 1
    controls_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="changed since promotion"):
        _verify_review_export(output / "annotations.reviewed.coco.json")


@pytest.mark.parametrize("fault", ["lineage", "leakage", "timestamp_duplicate"])
def test_export_rejects_bad_lineage_leakage_and_skips_duplicate_frames(batch_inputs,fault):
    control_path,lineage,registry,output,root = batch_inputs
    if fault == "lineage":
        data = json.loads(lineage.read_text())
        data["sample"]["sha256"] = "f"*64
        lineage.write_text(json.dumps(data))
        expected = "Lineage"
    elif fault == "leakage":
        data = json.loads(registry.read_text())
        data["splits"]["valid"]["batches"][0] = deepcopy(data["splits"]["train"]["batches"][0])
        registry.write_text(json.dumps(data))
        expected = "leakage"
    else:
        path = root / "train-batch/annotations.reviewed.coco.json"
        data = json.loads(path.read_text())
        data["images"][0]["source_timestamp_seconds"] = .2
        path.write_text(json.dumps(data))
        report = prepare_control_batch(control_path,lineage,registry,output,project_root=root)
        assert any(x["reason"] == "existing_training_timestamp" for x in report["withheld_controls"])
        return
    with pytest.raises(ValueError,match=expected):
        prepare_control_batch(control_path,lineage,registry,output,project_root=root)
    assert not output.exists()
