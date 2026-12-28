from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from football_vision.training.dataset import validate_coco_file, validate_split_registry

SPLITS: tuple[str, ...] = ("train", "valid", "test")
DEFAULT_SPLITS: tuple[str, ...] = ("train", "valid")
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_OUTPUT_ANNOTATIONS_NAME = "_annotations.coco.json"
_BATCH_PREFIX_HASH_LENGTH = 12


@dataclass(frozen=True)
class _PreparedSplit:
    name: str
    declared_batch_dir: str
    batch_dir: Path
    annotations_path: Path
    annotations_bytes: bytes
    annotations_sha256: str
    source_sha256: str
    parent_source_sha256: str | None
    source_match_id: str | None
    provenance_file: str | None
    provenance_sha256: str | None
    data: dict[str, Any]
    summary: dict[str, int]
    image_files: tuple[tuple[str, Path, str, int], ...]
    negative_images: int


@dataclass(frozen=True)
class _PreparedOutputSplit:
    name: str
    annotations_bytes: bytes
    annotations_sha256: str
    summary: dict[str, int]
    image_files: tuple[tuple[str, Path, str, int], ...]
    negative_images: int
    sources: tuple[dict[str, Any], ...]


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_root_for(registry_path: Path) -> Path | None:
    for candidate in (registry_path.parent, *registry_path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return None


def _resolve_batch_dir(
    value: str,
    *,
    registry_path: Path,
    project_root: Path | None,
) -> Path:
    declared = Path(value).expanduser()
    if declared.is_absolute():
        candidates = [declared]
    else:
        inferred_root = _project_root_for(registry_path)
        bases = [project_root, inferred_root, registry_path.parent, Path.cwd()]
        candidates = []
        for base in bases:
            if base is None:
                continue
            candidate = (base / declared).resolve()
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir():
            return resolved
    attempted = ", ".join(str(item) for item in candidates)
    raise ValueError(f"Batch directory does not exist for {value!r}; tried: {attempted}")


def _safe_image_name(value: Any) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError("Every image needs a non-empty file_name")
    if "/" in value or "\\" in value or "\x00" in value or Path(value).name != value:
        raise ValueError(f"Image file_name must be a safe basename, got {value!r}")
    if _portable_filename_key(value) == _portable_filename_key(
        _OUTPUT_ANNOTATIONS_NAME
    ):
        raise ValueError(
            f"Image file_name {value!r} is reserved for generated annotations"
        )
    return value


def _safe_sidecar_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or Path(value).name != value
    ):
        raise ValueError("provenance_file must be a safe basename within its batch")
    return value


def _portable_filename_key(value: str) -> str:
    """Normalize names so one dataset remains safe on case-insensitive filesystems."""
    return unicodedata.normalize("NFC", value).casefold()


def _prepare_split(
    split: str,
    record: dict[str, Any],
    *,
    registry_path: Path,
    project_root: Path | None,
) -> _PreparedSplit:
    declared_batch_dir = record.get("batch_dir")
    if not isinstance(declared_batch_dir, str) or not declared_batch_dir.strip():
        raise ValueError(f"Split {split!r} needs a non-empty batch_dir")
    source_sha256 = record.get("source_sha256")
    if not isinstance(source_sha256, str) or not _SHA256_PATTERN.fullmatch(source_sha256):
        raise ValueError(f"Split {split!r} needs a hexadecimal source_sha256")

    batch_dir = _resolve_batch_dir(
        declared_batch_dir,
        registry_path=registry_path,
        project_root=project_root,
    )
    annotations_path = batch_dir / "annotations.reviewed.coco.json"
    if not annotations_path.is_file():
        raise ValueError(f"Split {split!r} is missing {annotations_path.name}: {batch_dir}")

    negative_only = record.get("negative_only", False)
    if type(negative_only) is not bool or (negative_only and split != "train"):
        raise ValueError("Explicit negative-only supplements are supported only in train")
    summary = validate_coco_file(
        annotations_path,
        require_reviewed=True,
        task="ball",
        allow_negative_only=negative_only,
    )
    annotations_bytes = annotations_path.read_bytes()
    data = json.loads(annotations_bytes)
    if split == "train" and (
        data.get("spare_ball_annotations")
        or any(im.get("spare_balls") for im in data.get("images", []))
    ):
        raise ValueError(
            "Active-ball labels with spare balls cannot be silently used for generic "
            "detector training. Export all physical balls or use an identity-specific trainer."
        )
    recorded_source = data.get("info", {}).get("source_sha256")
    if not isinstance(recorded_source, str) or recorded_source.lower() != source_sha256.lower():
        raise ValueError(
            f"Split {split!r} source_sha256 does not match its reviewed annotations"
        )
    provenance_file = record.get("provenance_file")
    provenance_sha256 = record.get("provenance_sha256")
    provenance = data.get("info", {})
    if provenance_file is not None or provenance_sha256 is not None:
        sidecar_name = _safe_sidecar_name(provenance_file)
        if (
            not isinstance(provenance_sha256, str)
            or not _SHA256_PATTERN.fullmatch(provenance_sha256)
        ):
            raise ValueError("provenance_sha256 must be a hexadecimal SHA-256")
        sidecar_path = (batch_dir / sidecar_name).resolve()
        if sidecar_path.parent != batch_dir or not sidecar_path.is_file():
            raise ValueError(f"Split {split!r} is missing provenance sidecar {sidecar_name!r}")
        sidecar_bytes = sidecar_path.read_bytes()
        if _sha256_bytes(sidecar_bytes) != provenance_sha256.lower():
            raise ValueError(f"Split {split!r} provenance sidecar SHA-256 does not match")
        try:
            provenance = json.loads(sidecar_bytes)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Split {split!r} provenance sidecar is invalid JSON"
            ) from exc
        if not isinstance(provenance, dict):
            raise TypeError(f"Split {split!r} provenance sidecar must be an object")
        provenance_source = provenance.get("source_sha256")
        if (
            not isinstance(provenance_source, str)
            or provenance_source.lower() != source_sha256.lower()
        ):
            raise ValueError(
                f"Split {split!r} provenance source_sha256 does not match the batch"
            )

    parent_source_sha256 = record.get("parent_source_sha256")
    if parent_source_sha256 is not None:
        recorded_parent = provenance.get("parent_source_sha256")
        if (
            not isinstance(recorded_parent, str)
            or recorded_parent.lower() != str(parent_source_sha256).lower()
        ):
            raise ValueError(
                f"Split {split!r} parent_source_sha256 does not match its reviewed "
                "annotations"
            )
    source_match_id = record.get("source_match_id")
    if source_match_id is not None:
        recorded_match = provenance.get("source_match_id")
        if (
            not isinstance(recorded_match, str)
            or recorded_match.strip().casefold()
            != str(source_match_id).strip().casefold()
        ):
            raise ValueError(
                f"Split {split!r} source_match_id does not match its reviewed annotations"
            )

    expected_images = record.get("images")
    if expected_images is not None and (
        not isinstance(expected_images, int)
        or isinstance(expected_images, bool)
        or expected_images != summary["images"]
    ):
        raise ValueError(
            f"Split {split!r} registry image count does not match reviewed annotations"
        )

    source_images_dir = (batch_dir / "images").resolve()
    file_names: dict[str, str] = {}
    image_files: list[tuple[str, Path, str, int]] = []
    annotations_per_image = Counter(
        annotation["image_id"] for annotation in data.get("annotations", [])
    )
    for image in data["images"]:
        file_name = _safe_image_name(image.get("file_name"))
        name_key = _portable_filename_key(file_name)
        previous_name = file_names.get(name_key)
        if previous_name is not None:
            raise ValueError(
                f"Split {split!r} has case-insensitive duplicate image file_names "
                f"{previous_name!r} and {file_name!r}"
            )
        file_names[name_key] = file_name
        source_path = (source_images_dir / file_name).resolve()
        if source_path.parent != source_images_dir or not source_path.is_file():
            raise ValueError(f"Split {split!r} references a missing image: {file_name}")
        image_files.append(
            (file_name, source_path, _sha256_file(source_path), source_path.stat().st_size)
        )

    negative_images = sum(
        1 for image in data["images"] if annotations_per_image[image["id"]] == 0
    )
    return _PreparedSplit(
        name=split,
        declared_batch_dir=declared_batch_dir,
        batch_dir=batch_dir,
        annotations_path=annotations_path,
        annotations_bytes=annotations_bytes,
        annotations_sha256=_sha256_bytes(annotations_bytes),
        source_sha256=source_sha256.lower(),
        parent_source_sha256=(
            str(parent_source_sha256).lower()
            if parent_source_sha256 is not None
            else None
        ),
        source_match_id=(
            str(source_match_id) if source_match_id is not None else None
        ),
        provenance_file=(
            str(provenance_file) if provenance_file is not None else None
        ),
        provenance_sha256=(
            str(provenance_sha256).lower()
            if provenance_sha256 is not None
            else None
        ),
        data=data,
        summary=summary,
        image_files=tuple(image_files),
        negative_images=negative_images,
    )


def _split_batch_records(split: str, record: dict[str, Any]) -> list[dict[str, Any]]:
    batches = record.get("batches")
    if batches is None:
        return [record]
    if not isinstance(batches, list) or not batches:
        raise ValueError(f"Split {split!r} batches must be a non-empty list")
    if not all(isinstance(item, dict) for item in batches):
        raise TypeError(f"Every batch in split {split!r} must be an object")
    return batches


def _file_prefixes(items: list[_PreparedSplit]) -> list[str]:
    source_counts = Counter(item.source_sha256 for item in items)
    for length in range(_BATCH_PREFIX_HASH_LENGTH, 65):
        prefixes = [
            f"b-{item.source_sha256[:length]}"
            + (
                f"-{item.annotations_sha256[:length]}"
                if source_counts[item.source_sha256] > 1 else ""
            )
            for item in items
        ]
        if len(prefixes) == len(set(prefixes)):
            return prefixes
    raise ValueError("Repeated source batches contain identical reviewed annotation files")


def _source_manifest(
    item: _PreparedSplit, *, output_prefix: str | None
) -> dict[str, Any]:
    return {
        "source_batch_dir": item.declared_batch_dir,
        "source_sha256": item.source_sha256,
        "parent_source_sha256": item.parent_source_sha256,
        "source_match_id": item.source_match_id,
        "provenance_file": item.provenance_file,
        "provenance_sha256": item.provenance_sha256,
        "output_prefix": output_prefix,
        "source_reviewed_annotations_sha256": item.annotations_sha256,
        "images": item.summary["images"],
        "annotations": item.summary["annotations"],
        "negative_images": item.negative_images,
    }


def _build_output_split(
    split: str, items: list[_PreparedSplit]
) -> _PreparedOutputSplit:
    if len(items) == 1:
        item = items[0]
        return _PreparedOutputSplit(
            name=split,
            annotations_bytes=item.annotations_bytes,
            annotations_sha256=item.annotations_sha256,
            summary=item.summary,
            image_files=item.image_files,
            negative_images=item.negative_images,
            sources=(_source_manifest(item, output_prefix=None),),
        )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_files: list[tuple[str, Path, str, int]] = []
    sources: list[dict[str, Any]] = []
    prefixes = _file_prefixes(items)
    output_names: dict[str, str] = {}
    for item, prefix in zip(items, prefixes, strict=True):
        image_id_map: dict[int, int] = {}
        files_by_name = {record[0]: record[1:] for record in item.image_files}
        for image in item.data["images"]:
            original_name = _safe_image_name(image.get("file_name"))
            output_name = f"{prefix}-{original_name}"
            output_name_key = _portable_filename_key(output_name)
            previous_name = output_names.get(output_name_key)
            if previous_name is not None:
                raise ValueError(
                    "Merged split has case-insensitive duplicate output image names "
                    f"{previous_name!r} and {output_name!r}"
                )
            output_names[output_name_key] = output_name
            new_image_id = len(images) + 1
            image_id_map[image["id"]] = new_image_id
            images.append({**image, "id": new_image_id, "file_name": output_name})
            source_path, digest, size_bytes = files_by_name[original_name]
            image_files.append((output_name, source_path, digest, size_bytes))
        for annotation in item.data.get("annotations", []):
            annotations.append(
                {
                    **annotation,
                    "id": len(annotations) + 1,
                    "image_id": image_id_map[annotation["image_id"]],
                }
            )
        sources.append(_source_manifest(item, output_prefix=prefix))

    data = {
        "info": {
            "description": f"Football Vision Analyzer merged reviewed {split} ball data",
            "annotation_status": "reviewed",
            "annotation_task": "ball",
            "source_batches": [
                {
                    "source_sha256": item.source_sha256,
                    "parent_source_sha256": item.parent_source_sha256,
                    "source_match_id": item.source_match_id,
                    "output_prefix": prefix,
                }
                for item, prefix in zip(items, prefixes, strict=True)
            ],
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": items[0].data["categories"],
    }
    annotations_bytes = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    return _PreparedOutputSplit(
        name=split,
        annotations_bytes=annotations_bytes,
        annotations_sha256=_sha256_bytes(annotations_bytes),
        summary={
            "images": len(images),
            "annotations": len(annotations),
            "ball": len(annotations),
        },
        image_files=tuple(image_files),
        negative_images=sum(item.negative_images for item in items),
        sources=tuple(sources),
    )


def _reject_cross_split_image_duplicates(items: list[_PreparedOutputSplit]) -> None:
    images_by_sha256: dict[str, tuple[str, str]] = {}
    for item in items:
        for file_name, _source_path, digest, _size_bytes in item.image_files:
            previous = images_by_sha256.get(digest)
            if previous is not None and previous[0] != item.name:
                previous_split, previous_name = previous
                raise ValueError(
                    "Dataset leakage: identical image content appears in splits "
                    f"{previous_split!r} ({previous_name!r}) and "
                    f"{item.name!r} ({file_name!r})"
                )
            images_by_sha256.setdefault(digest, (item.name, file_name))


def _normalize_splits(splits: Iterable[str]) -> tuple[str, ...]:
    if isinstance(splits, str):
        raise TypeError("splits must be an iterable of split names, not a string")
    requested = tuple(splits)
    if not requested:
        raise ValueError("At least one split must be selected")
    unknown = set(requested) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unsupported dataset splits: {', '.join(sorted(unknown))}")
    if len(set(requested)) != len(requested):
        raise ValueError("Dataset splits must not contain duplicates")
    return tuple(split for split in SPLITS if split in requested)


def _omitted_split_manifest(record: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "reason": "not_selected",
        "locked": record.get("locked", False),
    }
    batches = record.get("batches")
    if batches is None:
        result.update(
            {
                "source_batch_dir": record.get("batch_dir"),
                "source_sha256": record.get("source_sha256"),
            }
        )
    else:
        result["source_batches"] = [
            {
                "source_batch_dir": batch.get("batch_dir"),
                "source_sha256": batch.get("source_sha256"),
                "parent_source_sha256": batch.get("parent_source_sha256"),
                "source_match_id": batch.get("source_match_id"),
            }
            for batch in batches
        ]
    return result


def _write_materialized_dataset(
    target: Path,
    *,
    prepared: list[_PreparedOutputSplit],
    registry: Path,
    registry_bytes: bytes,
    registry_data: dict[str, Any],
    selected_splits: tuple[str, ...],
) -> dict[str, Any]:
    target.mkdir(parents=True, exist_ok=False)
    checksum_records: list[tuple[str, str]] = []
    split_manifest: dict[str, Any] = {}
    for item in prepared:
        split_dir = target / item.name
        split_dir.mkdir()
        annotation_output = split_dir / _OUTPUT_ANNOTATIONS_NAME
        annotation_output.write_bytes(item.annotations_bytes)
        annotation_relative = annotation_output.relative_to(target).as_posix()
        checksum_records.append((item.annotations_sha256, annotation_relative))

        image_manifest = []
        for file_name, source_path, expected_hash, size_bytes in item.image_files:
            output_path = split_dir / file_name
            shutil.copyfile(source_path, output_path)
            actual_hash = _sha256_file(output_path)
            if actual_hash != expected_hash:
                raise RuntimeError(f"Checksum mismatch after copying {file_name!r}")
            relative_path = output_path.relative_to(target).as_posix()
            checksum_records.append((actual_hash, relative_path))
            image_manifest.append(
                {
                    "file_name": file_name,
                    "sha256": actual_hash,
                    "size_bytes": size_bytes,
                }
            )

        split_record: dict[str, Any] = {
            "output_annotations": annotation_relative,
            "output_annotations_sha256": item.annotations_sha256,
            "images": item.summary["images"],
            "annotations": item.summary["annotations"],
            "negative_images": item.negative_images,
            "source_batches": list(item.sources),
            "files": image_manifest,
        }
        if len(item.sources) == 1:
            source = item.sources[0]
            split_record.update(
                {
                    "source_batch_dir": source["source_batch_dir"],
                    "source_sha256": source["source_sha256"],
                    "source_reviewed_annotations_sha256": source[
                        "source_reviewed_annotations_sha256"
                    ],
                }
            )
        split_manifest[item.name] = split_record

    manifest = {
        "schema_version": "2.0",
        "dataset_format": "RF-DETR COCO",
        "annotation_task": "ball",
        "source_registry": str(registry),
        "source_registry_sha256": _sha256_bytes(registry_bytes),
        "materialized_splits": list(selected_splits),
        "splits": split_manifest,
        "omitted_splits": {
            split: _omitted_split_manifest(registry_data["splits"][split])
            for split in SPLITS
            if split not in selected_splits
        },
    }
    manifest_path = target / "dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checksum_records.append((_sha256_file(manifest_path), manifest_path.name))
    checksum_records.sort(key=lambda item: item[1])
    (target / "checksums.sha256").write_text(
        "".join(f"{digest}  {relative_path}\n" for digest, relative_path in checksum_records),
        encoding="utf-8",
    )
    return manifest


def materialize_reviewed_ball_dataset(
    registry_path: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path | None = None,
    splits: Iterable[str] = DEFAULT_SPLITS,
) -> dict[str, Any]:
    """Build an RF-DETR COCO directory from strictly reviewed ball batches.

    The selected inputs are validated before the output directory is populated. By
    default only train and validation are prepared, so a locked test split can remain
    unreviewed until final evaluation. Pass all three split names for a final dataset.
    A single legacy COCO file is copied byte-for-byte. Multiple reviewed batches in
    one split are merged deterministically, including every negative image.
    """
    registry = Path(registry_path).expanduser().resolve()
    if not registry.is_file():
        raise ValueError(f"Split registry does not exist: {registry}")
    validate_split_registry(registry, expected_task="ball")
    registry_bytes = registry.read_bytes()
    registry_data = json.loads(registry_bytes)
    selected_splits = _normalize_splits(splits)

    explicit_root = (
        Path(project_root).expanduser().resolve() if project_root is not None else None
    )
    prepared: list[_PreparedOutputSplit] = []
    for split in selected_splits:
        record = registry_data["splits"].get(split)
        if not isinstance(record, dict):
            raise TypeError(f"Split {split!r} must be an object")
        batch_items = [
            _prepare_split(
                split,
                batch_record,
                registry_path=registry,
                project_root=explicit_root,
            )
            for batch_record in _split_batch_records(split, record)
        ]
        prepared.append(
            _build_output_split(
                split,
                batch_items,
            )
        )
    _reject_cross_split_image_duplicates(prepared)

    target = Path(output_dir).expanduser().resolve()
    if target.exists():
        if not target.is_dir():
            raise ValueError(f"Output path is not a directory: {target}")
        if any(target.iterdir()):
            raise ValueError(f"Output directory is not empty: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target_preexisted = target.exists()
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}-staging-", dir=target.parent)
    ).resolve()
    try:
        staging.rmdir()
        manifest = _write_materialized_dataset(
            staging,
            prepared=prepared,
            registry=registry,
            registry_bytes=registry_bytes,
            registry_data=registry_data,
            selected_splits=selected_splits,
        )
        if target_preexisted:
            target.rmdir()
        staging.replace(target)
    except Exception:
        if staging.is_dir():
            shutil.rmtree(staging)
        if target_preexisted and not target.exists():
            target.mkdir(parents=True)
        raise
    return manifest
