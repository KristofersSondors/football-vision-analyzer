from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import football_vision.training.materialize as materialize_module
from football_vision.training.materialize import materialize_reviewed_ball_dataset


def test_spare_labels_cannot_silently_become_detector_negatives(tmp_path):
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    source = registry.parent / "train-batch/annotations.reviewed.coco.json"
    data = json.loads(source.read_text())
    data["images"][1]["spare_balls"] = [[30, 20, 8, 8]]
    data["spare_ball_annotations"] = [
        {"image_id": 2, "bbox": [30, 20, 8, 8], "role": "spare_ball"}
    ]
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="spare balls"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_checksums(dataset_dir: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    checksum_path = dataset_dir / "checksums.sha256"
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, relative_path = line.split("  ", maxsplit=1)
        assert relative_path not in records
        records[relative_path] = digest
        assert _sha256(dataset_dir / relative_path) == digest
    return records


def _write_reviewed_batch(batch_dir: Path, source_sha256: str) -> None:
    images_dir = batch_dir / "images"
    images_dir.mkdir(parents=True)
    (images_dir / "positive.jpg").write_bytes(b"positive-" + source_sha256.encode())
    (images_dir / "negative.jpg").write_bytes(b"negative-" + source_sha256.encode())
    data = {
        "info": {
            "annotation_task": "ball",
            "annotation_status": "reviewed",
            "source_sha256": source_sha256,
        },
        "licenses": [],
        "images": [
            {
                "id": 1,
                "file_name": "positive.jpg",
                "width": 100,
                "height": 60,
                "review_status": "reviewed",
                "ball_visibility": "visible_clear",
            },
            {
                "id": 2,
                "file_name": "negative.jpg",
                "width": 100,
                "height": 60,
                "review_status": "reviewed",
                "ball_visibility": "out_of_frame",
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 12, 6, 5],
                "area": 30,
                "iscrowd": 0,
            }
        ],
        "categories": [
            {"id": 1, "name": "ball", "supercategory": "football_object"}
        ],
    }
    (batch_dir / "annotations.reviewed.coco.json").write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def _add_reviewed_provenance(
    batch_dir: Path, *, parent_source_sha256: str, source_match_id: str
) -> None:
    annotations_path = batch_dir / "annotations.reviewed.coco.json"
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    data["info"]["parent_source_sha256"] = parent_source_sha256
    data["info"]["source_match_id"] = source_match_id
    annotations_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_provenance_sidecar(
    batch_dir: Path,
    *,
    source_sha256: str,
    parent_source_sha256: str,
    source_match_id: str,
) -> tuple[str, str]:
    name = "parent-source-provenance.json"
    path = batch_dir / name
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source_sha256": source_sha256,
                "parent_source_sha256": parent_source_sha256,
                "source_match_id": source_match_id,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return name, _sha256(path)


def _make_registry(
    root: Path,
    *,
    registry_relative: bool = False,
) -> tuple[Path, dict[str, str]]:
    registry_dir = root / "data" / "annotations"
    registry_dir.mkdir(parents=True)
    hashes = {"train": "1" * 64, "valid": "2" * 64, "test": "3" * 64}
    splits = {}
    for split, source_hash in hashes.items():
        batch_dir = registry_dir / f"{split}-batch"
        _write_reviewed_batch(batch_dir, source_hash)
        splits[split] = {
            "batch_dir": (
                f"{split}-batch"
                if registry_relative
                else f"data/annotations/{split}-batch"
            ),
            "source_sha256": source_hash,
            "images": 2,
        }
    registry = registry_dir / "splits.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "annotation_task": "ball",
                "splits": splits,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return registry, hashes


def _upgrade_registry_to_v2(registry: Path) -> dict:
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["schema_version"] = "2.0"
    for index, split in enumerate(("train", "valid", "test"), start=10):
        record = data["splits"][split]
        parent_hash = format(index, "x") * 64
        match_id = f"{split}-match"
        _add_reviewed_provenance(
            registry.parent / Path(record["batch_dir"]).name,
            parent_source_sha256=parent_hash,
            source_match_id=match_id,
        )
        record["parent_source_sha256"] = parent_hash
        record["source_match_id"] = match_id
        data["splits"][split] = {"batches": [record], **(
            {"locked": True} if record.get("locked") else {}
        )}
    registry.write_text(json.dumps(data), encoding="utf-8")
    return data


def test_materializes_rfdetr_layout_and_preserves_negative_images(tmp_path) -> None:
    project = tmp_path / "project"
    (project / "pyproject.toml").parent.mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    registry, hashes = _make_registry(project)
    output = project / "data" / "processed" / "football-ball-v1"

    manifest = materialize_reviewed_ball_dataset(registry, output)

    assert {path.name for path in output.iterdir()} == {
        "train",
        "valid",
        "dataset-manifest.json",
        "checksums.sha256",
    }
    for split in ("train", "valid"):
        split_dir = output / split
        assert {path.name for path in split_dir.iterdir()} == {
            "_annotations.coco.json",
            "positive.jpg",
            "negative.jpg",
        }
        materialized = json.loads(
            (split_dir / "_annotations.coco.json").read_text(encoding="utf-8")
        )
        assert len(materialized["images"]) == 2
        assert {item["image_id"] for item in materialized["annotations"]} == {1}
        assert manifest["splits"][split]["negative_images"] == 1
        assert manifest["splits"][split]["source_sha256"] == hashes[split]
        assert _sha256(split_dir / "_annotations.coco.json") == manifest["splits"][split][
            "source_reviewed_annotations_sha256"
        ]
        assert manifest["splits"][split]["output_annotations_sha256"] == _sha256(
            split_dir / "_annotations.coco.json"
        )
        assert manifest["splits"][split]["source_batches"][0]["output_prefix"] is None
    checksums = _verified_checksums(output)
    assert "train/negative.jpg" in checksums
    assert "dataset-manifest.json" in checksums
    assert len(checksums) == 7
    assert manifest["materialized_splits"] == ["train", "valid"]
    assert manifest["omitted_splits"] == {
        "test": {
            "reason": "not_selected",
            "locked": False,
            "source_batch_dir": "data/annotations/test-batch",
            "source_sha256": hashes["test"],
        }
    }


def test_can_include_locked_test_split_for_final_evaluation(tmp_path) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    registry_data["splits"]["test"]["locked"] = True
    registry.write_text(json.dumps(registry_data), encoding="utf-8")
    output = tmp_path / "output"

    manifest = materialize_reviewed_ball_dataset(
        registry, output, splits=("train", "valid", "test")
    )

    assert manifest["materialized_splits"] == ["train", "valid", "test"]
    assert manifest["omitted_splits"] == {}
    assert manifest["splits"]["test"]["source_sha256"] == hashes["test"]
    assert (output / "test" / "_annotations.coco.json").is_file()


def test_default_omits_locked_unreviewed_test_split(tmp_path) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    test_batch = registry.parent / "test-batch"
    (test_batch / "annotations.reviewed.coco.json").unlink()
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    registry_data["splits"]["test"]["locked"] = True
    registry.write_text(json.dumps(registry_data), encoding="utf-8")

    manifest = materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert set(manifest["splits"]) == {"train", "valid"}
    assert manifest["omitted_splits"]["test"]["locked"] is True
    assert manifest["omitted_splits"]["test"]["source_sha256"] == hashes["test"]


@pytest.mark.parametrize(
    ("splits", "expected"),
    [
        ((), "At least one"),
        (("train", "train"), "duplicates"),
        (("train", "holdout"), "Unsupported"),
        ("train", "not a string"),
    ],
)
def test_rejects_invalid_split_selection(tmp_path, splits, expected: str) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)

    with pytest.raises((TypeError, ValueError), match=expected):
        materialize_reviewed_ball_dataset(
            registry, tmp_path / "output", splits=splits
        )


def test_resolves_batch_paths_relative_to_registry(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)

    manifest = materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert manifest["splits"]["train"]["images"] == 2


def test_refuses_non_empty_output_before_copying(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    output = tmp_path / "output"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(ValueError, match="not empty"):
        materialize_reviewed_ball_dataset(registry, output)

    assert marker.read_text(encoding="utf-8") == "do not overwrite"
    assert list(output.iterdir()) == [marker]


def test_copy_failure_leaves_no_partial_dataset(tmp_path, monkeypatch) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    output = tmp_path / "output"
    output.mkdir()

    def fail_copy(_source, _target):
        raise OSError("injected copy failure")

    monkeypatch.setattr(materialize_module.shutil, "copyfile", fail_copy)
    with pytest.raises(OSError, match="injected copy failure"):
        materialize_reviewed_ball_dataset(registry, output)

    assert output.is_dir()
    assert not any(output.iterdir())
    assert not list(tmp_path.glob(".output-staging-*"))


@pytest.mark.parametrize("fault", ["source_hash", "image_count", "unsafe_name", "missing_image"])
def test_rejects_invalid_provenance_or_image_references(tmp_path, fault: str) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    train_batch = registry.parent / "train-batch"
    annotations_path = train_batch / "annotations.reviewed.coco.json"
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))

    if fault == "source_hash":
        annotations["info"]["source_sha256"] = "4" * 64
        expected = "source_sha256"
    elif fault == "image_count":
        registry_data["splits"]["train"]["images"] = 99
        expected = "image count"
    elif fault == "unsafe_name":
        annotations["images"][0]["file_name"] = "../positive.jpg"
        expected = "safe basename"
    else:
        (train_batch / "images" / "positive.jpg").unlink()
        expected = "missing image"

    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    registry.write_text(json.dumps(registry_data), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert not (tmp_path / "output").exists()


def test_rejects_image_name_reserved_for_materialized_annotations(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    annotations_path = (
        registry.parent / "train-batch" / "annotations.reviewed.coco.json"
    )
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    annotations["images"][0]["file_name"] = "_ANNOTATIONS.COCO.JSON"
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    with pytest.raises(ValueError, match="reserved for generated annotations"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert not (tmp_path / "output").exists()


def test_rejects_case_insensitive_duplicate_image_names(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    annotations_path = (
        registry.parent / "train-batch" / "annotations.reviewed.coco.json"
    )
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    annotations["images"][1]["file_name"] = "POSITIVE.JPG"
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    with pytest.raises(ValueError, match="case-insensitive duplicate"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert not (tmp_path / "output").exists()


def test_rejects_identical_image_content_across_selected_splits(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    train_image = registry.parent / "train-batch" / "images" / "positive.jpg"
    valid_image = registry.parent / "valid-batch" / "images" / "positive.jpg"
    valid_image.write_bytes(train_image.read_bytes())

    with pytest.raises(ValueError, match="identical image content.*train.*valid"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    assert not (tmp_path / "output").exists()


def test_merges_multiple_reviewed_batches_with_stable_ids_and_names(tmp_path) -> None:
    project = tmp_path / "project"
    registry, hashes = _make_registry(project, registry_relative=True)
    extra_hash = "4" * 64
    data = _upgrade_registry_to_v2(registry)
    parent_hash = data["splits"]["train"]["batches"][0]["parent_source_sha256"]
    match_id = data["splits"]["train"]["batches"][0]["source_match_id"]
    extra_batch = registry.parent / "train-extra"
    _write_reviewed_batch(extra_batch, extra_hash)
    _add_reviewed_provenance(
        extra_batch,
        parent_source_sha256=parent_hash,
        source_match_id=match_id,
    )
    data["splits"]["train"]["batches"].append(
        {
            "batch_dir": "train-extra",
            "source_sha256": extra_hash,
            "parent_source_sha256": parent_hash,
            "source_match_id": match_id,
            "images": 2,
        }
    )
    registry.write_text(json.dumps(data), encoding="utf-8")

    output = project / "materialized"
    manifest = materialize_reviewed_ball_dataset(registry, output)
    merged = json.loads(
        (output / "train" / "_annotations.coco.json").read_text(encoding="utf-8")
    )

    assert [image["id"] for image in merged["images"]] == [1, 2, 3, 4]
    assert [annotation["id"] for annotation in merged["annotations"]] == [1, 2]
    assert {annotation["image_id"] for annotation in merged["annotations"]} == {1, 3}
    assert {image["file_name"] for image in merged["images"]} == {
        f"b-{hashes['train'][:12]}-positive.jpg",
        f"b-{hashes['train'][:12]}-negative.jpg",
        f"b-{extra_hash[:12]}-positive.jpg",
        f"b-{extra_hash[:12]}-negative.jpg",
    }
    assert all(image["review_status"] == "reviewed" for image in merged["images"])
    assert manifest["splits"]["train"]["images"] == 4
    assert manifest["splits"]["train"]["annotations"] == 2
    assert manifest["splits"]["train"]["negative_images"] == 2
    assert len(manifest["splits"]["train"]["source_batches"]) == 2
    assert {
        source["source_sha256"]: source["output_prefix"]
        for source in manifest["splits"]["train"]["source_batches"]
    } == {
        hashes["train"]: f"b-{hashes['train'][:12]}",
        extra_hash: f"b-{extra_hash[:12]}",
    }
    assert {
        source["source_sha256"]: source["output_prefix"]
        for source in merged["info"]["source_batches"]
    } == {
        hashes["train"]: f"b-{hashes['train'][:12]}",
        extra_hash: f"b-{extra_hash[:12]}",
    }
    assert manifest["splits"]["train"]["output_annotations_sha256"] == _sha256(
        output / "train" / "_annotations.coco.json"
    )
    assert len(list((output / "train").glob("*.jpg"))) == 4


def test_hash_prefix_expands_deterministically_when_short_prefixes_match(tmp_path) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    data = _upgrade_registry_to_v2(registry)
    first_batch = data["splits"]["train"]["batches"][0]
    extra_hash = hashes["train"][:12] + "4" * 52
    extra_batch = registry.parent / "train-extra"
    _write_reviewed_batch(extra_batch, extra_hash)
    _add_reviewed_provenance(
        extra_batch,
        parent_source_sha256=first_batch["parent_source_sha256"],
        source_match_id=first_batch["source_match_id"],
    )
    data["splits"]["train"]["batches"].append(
        {
            "batch_dir": "train-extra",
            "source_sha256": extra_hash,
            "parent_source_sha256": first_batch["parent_source_sha256"],
            "source_match_id": first_batch["source_match_id"],
            "images": 2,
        }
    )
    registry.write_text(json.dumps(data), encoding="utf-8")

    manifest = materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    prefixes = {
        source["source_sha256"]: source["output_prefix"]
        for source in manifest["splits"]["train"]["source_batches"]
    }
    assert prefixes == {
        hashes["train"]: f"b-{hashes['train'][:13]}",
        extra_hash: f"b-{extra_hash[:13]}",
    }


def test_multiple_distinct_batches_from_same_video_have_stable_unique_prefixes(tmp_path):
    registry, _hashes = _make_registry(tmp_path, registry_relative=True)
    data = _upgrade_registry_to_v2(registry)
    first = data["splits"]["train"]["batches"][0]
    extra_batch = registry.parent / "train-extra"
    _write_reviewed_batch(extra_batch, first["source_sha256"])
    _add_reviewed_provenance(extra_batch,
                            parent_source_sha256=first["parent_source_sha256"],
                            source_match_id=first["source_match_id"])
    reviewed_path = extra_batch / "annotations.reviewed.coco.json"
    reviewed = json.loads(reviewed_path.read_text(encoding="utf-8"))
    for image in reviewed["images"]:
        image["source_frame_index"] = 100 + image["id"]
        (extra_batch / "images" / image["file_name"]).write_bytes(b"second-" + str(image).encode())
    reviewed_path.write_text(json.dumps(reviewed), encoding="utf-8")
    data["splits"]["train"]["batches"].append({**first, "batch_dir": "train-extra"})
    registry.write_text(json.dumps(data), encoding="utf-8")

    first_run = materialize_reviewed_ball_dataset(registry, tmp_path / "dataset-one")
    second_run = materialize_reviewed_ball_dataset(registry, tmp_path / "dataset-two")
    sources = first_run["splits"]["train"]["source_batches"]
    prefixes = [source["output_prefix"] for source in sources]
    assert len(set(prefixes)) == 2
    assert all(prefix.startswith("b-" + first["source_sha256"][:12]) for prefix in prefixes)
    assert sources == second_run["splits"]["train"]["source_batches"]
    assert first_run["splits"]["train"]["images"] == 4
    _verified_checksums(tmp_path / "dataset-one")


def test_registry_rejects_the_same_annotation_batch_listed_twice(tmp_path):
    registry, _hashes = _make_registry(tmp_path)
    data = _upgrade_registry_to_v2(registry)
    first = data["splits"]["train"]["batches"][0]
    data["splits"]["train"]["batches"].append(dict(first))
    registry.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats annotation batch"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "dataset")


@pytest.mark.parametrize("shared_identity", ["source_match_id", "parent_source_sha256"])
def test_registry_v2_rejects_match_identity_across_splits(
    tmp_path, shared_identity: str
) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    data = _upgrade_registry_to_v2(registry)
    shared_match = "shared-match"
    shared_parent = "a" * 64
    for split, unique_parent in (("train", "b" * 64), ("valid", "c" * 64)):
        batch = data["splits"][split]["batches"][0]
        batch["parent_source_sha256"] = (
            shared_parent if shared_identity == "parent_source_sha256" else unique_parent
        )
        batch["source_match_id"] = (
            shared_match if shared_identity == "source_match_id" else f"{split}-match"
        )
    registry.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset leakage"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")


def test_registry_v2_requires_parent_hash_and_match_id(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    data = _upgrade_registry_to_v2(registry)
    data["splits"]["train"]["batches"][0].pop("parent_source_sha256")
    registry.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="parent_source_sha256"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")


def test_registry_v2_requires_batch_mode_for_every_split(tmp_path) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["schema_version"] = "2.0"
    data["splits"]["train"] = {"batches": [data["splits"]["train"]]}
    registry.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="batches lists for every split"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")


def test_registry_v2_rejects_parent_hash_used_as_another_split_source(tmp_path) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    data = _upgrade_registry_to_v2(registry)
    data["splits"]["train"]["batches"][0]["parent_source_sha256"] = hashes[
        "valid"
    ]
    registry.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset leakage"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("parent_source_sha256", "parent_source_sha256"),
        ("source_match_id", "source_match_id"),
    ],
)
def test_materializer_verifies_reviewed_match_provenance(
    tmp_path, field: str, expected: str
) -> None:
    registry, _ = _make_registry(tmp_path, registry_relative=True)
    parent_hash = "a" * 64
    match_id = "train-match"
    _add_reviewed_provenance(
        registry.parent / "train-batch",
        parent_source_sha256=parent_hash,
        source_match_id=match_id,
    )
    data = _upgrade_registry_to_v2(registry)
    train = data["splits"]["train"]["batches"][0]
    reviewed_path = registry.parent / "train-batch" / "annotations.reviewed.coco.json"
    reviewed = json.loads(reviewed_path.read_text(encoding="utf-8"))
    reviewed["info"]["parent_source_sha256"] = parent_hash
    reviewed["info"]["source_match_id"] = match_id
    reviewed_path.write_text(json.dumps(reviewed), encoding="utf-8")
    train["parent_source_sha256"] = (
        "f" * 64 if field == "parent_source_sha256" else parent_hash
    )
    train["source_match_id"] = (
        "different-match" if field == "source_match_id" else match_id
    )
    registry.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")


def test_hashed_sidecar_adds_parent_provenance_without_rewriting_reviewed_coco(
    tmp_path,
) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    original_annotations = (
        registry.parent / "train-batch" / "annotations.reviewed.coco.json"
    ).read_bytes()
    parent_hash = "a" * 64
    match_id = "legacy-train-match"
    sidecar_name, sidecar_hash = _write_provenance_sidecar(
        registry.parent / "train-batch",
        source_sha256=hashes["train"],
        parent_source_sha256=parent_hash,
        source_match_id=match_id,
    )
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["splits"]["train"].update(
        {
            "parent_source_sha256": parent_hash,
            "source_match_id": match_id,
            "provenance_file": sidecar_name,
            "provenance_sha256": sidecar_hash,
        }
    )
    registry.write_text(json.dumps(data), encoding="utf-8")

    manifest = materialize_reviewed_ball_dataset(registry, tmp_path / "output")

    source = manifest["splits"]["train"]["source_batches"][0]
    assert source["provenance_file"] == sidecar_name
    assert source["provenance_sha256"] == sidecar_hash
    assert (
        registry.parent / "train-batch" / "annotations.reviewed.coco.json"
    ).read_bytes() == original_annotations


def test_rejects_tampered_parent_provenance_sidecar(tmp_path) -> None:
    registry, hashes = _make_registry(tmp_path, registry_relative=True)
    parent_hash = "a" * 64
    sidecar_name, sidecar_hash = _write_provenance_sidecar(
        registry.parent / "train-batch",
        source_sha256=hashes["train"],
        parent_source_sha256=parent_hash,
        source_match_id="legacy-train-match",
    )
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["splits"]["train"].update(
        {
            "parent_source_sha256": parent_hash,
            "source_match_id": "legacy-train-match",
            "provenance_file": sidecar_name,
            "provenance_sha256": sidecar_hash,
        }
    )
    registry.write_text(json.dumps(data), encoding="utf-8")
    (registry.parent / "train-batch" / sidecar_name).write_text(
        "{}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="sidecar SHA-256"):
        materialize_reviewed_ball_dataset(registry, tmp_path / "output")
