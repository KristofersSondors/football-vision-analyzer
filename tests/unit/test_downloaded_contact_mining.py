import copy
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def miner(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("mine_downloaded_partial_neighbors")
    monkeypatch.setattr(module, "BASE", tmp_path / "labels.json")
    monkeypatch.setattr(module, "SOURCES", {"train-video": {"name": "train", "quota": 10}})
    return module


def data(images, annotations):
    return {"info": {"source_batches": [{"source_sha256": "train-video", "source_match_id": "train-match", "output_prefix": "train"},
        {"source_sha256": "held-out-video", "source_match_id": "held-out-match", "output_prefix": "valid"}]},
        "images": images, "annotations": annotations}


def image(iid, frame, **extra):
    return {"id": iid, "file_name": f"train-{iid}.png", "source_frame_index": frame,
        "source_timestamp_seconds": frame / 25, "ball_visibility": "visible_partial", **extra}


def write(module, payload):
    module.BASE.write_text(json.dumps(payload), encoding="utf-8")


def test_native_crop_box_is_mapped_back_without_resizing(miner):
    write(miner, data([image(1, 100, source_crop_xywh=[1500, 400, 512, 512])],
        [{"image_id": 1, "bbox": [12, 18, 9, 10]}]))
    _, occupied, selected = miner.plan()
    assert selected[0]["box"] == [1512, 418, 9, 10]
    assert occupied["train-video"] == {100}


def test_visible_near_hands_is_not_automatically_a_partial_contact_anchor(miner):
    write(miner, data([image(1, 100, ball_context="player_hands"), image(2, 200),
        image(3, 300, ball_visibility="visible_clear")], [{"image_id": 1, "bbox": [1, 2, 3, 4]},
        {"image_id": 3, "bbox": [1, 2, 3, 4]}]))
    _, occupied, selected = miner.plan()
    assert not selected
    assert occupied["train-video"] == {100, 200, 300}


def test_event_spacing_and_deduplication(miner):
    write(miner, data([image(1, 100), image(2, 101), image(3, 149), image(4, 150)],
        [{"image_id": n, "bbox": [1, 2, 3, 4]} for n in range(1, 5)]))
    _, _, selected = miner.plan()
    assert [r["anchor_frame"] for r in selected] == [100, 150]


def test_unknown_or_heldout_source_is_not_selected(miner):
    im = dict(image(1, 100), file_name="valid-1.png")
    write(miner, data([im], [{"image_id": 1, "bbox": [1, 2, 3, 4]}]))
    _, occupied, selected = miner.plan()
    assert not selected and not occupied


def test_plan_is_read_only_and_preserves_annotation_payload(miner):
    payload = data([image(1, 100)], [{"image_id": 1, "bbox": [1, 2, 3, 4]}])
    before = copy.deepcopy(payload)
    write(miner, payload)
    original = miner.BASE.read_bytes()
    result, _, _ = miner.plan()
    assert result == before and miner.BASE.read_bytes() == original
    assert list(miner.BASE.parent.iterdir()) == [miner.BASE]
