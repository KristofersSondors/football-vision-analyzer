from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_LIGHTNING_MODEL_PREFIX = "model."
_COMPILED_MODEL_PREFIX = "_orig_mod."
_MIN_SOURCE_MODEL_KEY_COVERAGE = 0.90
_MIN_POSTCHECK_KEY_COVERAGE = 0.98
_REQUIRED_MODEL_KEYS = frozenset({"class_embed.weight", "class_embed.bias"})


class CheckpointConversionError(ValueError):
    """Raised when a checkpoint cannot be converted without guessing."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a trusted local RF-DETR PyTorch Lightning .ckpt into the "
            "smaller deployable .pth format"
        )
    )
    parser.add_argument("checkpoint", type=Path, help="Trusted local Lightning .ckpt file")
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination .pth file (default: checkpoint path with a .pth suffix)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing destination (disabled by default)",
    )
    parser.add_argument(
        "--postcheck",
        action="store_true",
        help=("Safely reload the output and construct it with RFDETR.from_checkpoint on CPU"),
    )
    return parser


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch is required; install the project "training" extra first'
        ) from exc
    return torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_json_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CheckpointConversionError(f"{label} must be a JSON object")
    return value


def _load_training_config(path: Path) -> tuple[dict[str, Any], dict[str, Any], str, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Adjacent RF-DETR training configuration does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CheckpointConversionError(
            f"Training configuration is not valid JSON: {path}: {exc}"
        ) from exc

    root = _require_json_object(document, "training_config.json root")
    train_config = _require_json_object(root.get("train_config"), "train_config")
    model_config = _require_json_object(root.get("model_config"), "model_config")
    if not train_config:
        raise CheckpointConversionError("train_config must not be empty")
    if not model_config:
        raise CheckpointConversionError("model_config must not be empty")

    model_name = model_config.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise CheckpointConversionError("model_config.model_name must be a non-empty string")
    model_name = model_name.strip()

    class_names = root.get("class_names")
    if (
        not isinstance(class_names, list)
        or not class_names
        or any(not isinstance(name, str) or not name.strip() for name in class_names)
    ):
        raise CheckpointConversionError(
            "training_config.json class_names must be a non-empty list of strings"
        )
    normalized_class_names = [name.strip() for name in class_names]
    if train_config.get("class_names") != class_names:
        raise CheckpointConversionError(
            "train_config.class_names must exactly match top-level class_names"
        )
    if model_config.get("num_classes") != len(class_names):
        raise CheckpointConversionError(
            "model_config.num_classes must equal the number of class_names"
        )

    return train_config, model_config, model_name, normalized_class_names


def _require_non_negative_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CheckpointConversionError(
            f"Lightning checkpoint {label} must be a non-negative integer"
        )
    return value


def _extract_model_state(
    checkpoint: Mapping[str, Any], torch_module: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointConversionError(
            "Lightning checkpoint must contain a non-empty state_dict mapping"
        )

    source_keys = list(state_dict)
    if any(not isinstance(key, str) for key in source_keys):
        raise CheckpointConversionError("Every state_dict key must be a string")

    prefixed_keys = [key for key in source_keys if key.startswith(_LIGHTNING_MODEL_PREFIX)]
    coverage = len(prefixed_keys) / len(source_keys)
    if not prefixed_keys or coverage < _MIN_SOURCE_MODEL_KEY_COVERAGE:
        raise CheckpointConversionError(
            "Too few Lightning state_dict keys belong to model.: "
            f"{len(prefixed_keys)}/{len(source_keys)} ({coverage:.1%}); "
            f"required at least {_MIN_SOURCE_MODEL_KEY_COVERAGE:.0%}"
        )

    model_state: dict[str, Any] = {}
    for source_key in prefixed_keys:
        target_key = source_key.removeprefix(_LIGHTNING_MODEL_PREFIX)
        if target_key.startswith(_COMPILED_MODEL_PREFIX):
            target_key = target_key.removeprefix(_COMPILED_MODEL_PREFIX)
        if not target_key:
            raise CheckpointConversionError(
                f"State key {source_key!r} becomes empty after prefix removal"
            )
        if target_key in model_state:
            raise CheckpointConversionError(
                f"Multiple Lightning state keys normalize to the same model key: {target_key!r}"
            )
        value = state_dict[source_key]
        if not torch_module.is_tensor(value):
            raise CheckpointConversionError(f"state_dict value for {source_key!r} is not a tensor")
        model_state[target_key] = value

    missing_required = sorted(_REQUIRED_MODEL_KEYS - model_state.keys())
    if missing_required:
        raise CheckpointConversionError(
            "Converted state is missing RF-DETR detection-head keys: " + ", ".join(missing_required)
        )

    details = {
        "source_state_keys": len(source_keys),
        "model_keys": len(model_state),
        "ignored_state_keys": len(source_keys) - len(prefixed_keys),
        "model_key_coverage": coverage,
    }
    return model_state, details


def _rfdetr_version() -> str:
    try:
        return importlib.metadata.version("rfdetr")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            'RF-DETR is required; install the project "training" extra first'
        ) from exc


def _atomic_torch_save(
    payload: dict[str, Any],
    output_path: Path,
    *,
    torch_module: Any,
    overwrite: bool,
    postcheck: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Destination already exists (use --overwrite to replace it): {output_path}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch_module.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())

        # Verify the staged bytes before publication so a failed check cannot
        # leave a broken candidate behind or replace a working checkpoint.
        postcheck_result = (
            postcheck(temporary_path) if postcheck is not None else {"status": "not_requested"}
        )

        if overwrite:
            os.replace(temporary_path, output_path)
        else:
            # A hard-link publication is atomic and cannot overwrite a destination
            # created after the early existence check. Both paths are in one directory,
            # so they are guaranteed to be on the same filesystem.
            try:
                os.link(temporary_path, output_path)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Destination appeared during conversion and was not overwritten: {output_path}"
                ) from exc
            temporary_path.unlink()
        return postcheck_result
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _model_state_dict_from_facade(model: Any) -> Mapping[str, Any]:
    wrapper = getattr(model, "model", None)
    inner_model = getattr(wrapper, "model", None)
    state_dict_method = getattr(inner_model, "state_dict", None)
    if not callable(state_dict_method):
        raise CheckpointConversionError(
            "RFDETR.from_checkpoint returned a model whose state_dict is unavailable"
        )
    state_dict = state_dict_method()
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointConversionError(
            "RFDETR.from_checkpoint returned an empty or invalid model state_dict"
        )
    return state_dict


def _postcheck_deployable_checkpoint(
    path: Path,
    *,
    expected_shapes: Mapping[str, tuple[int, ...]],
    expected_model_name: str,
    expected_class_names: list[str],
) -> dict[str, Any]:
    try:
        from rfdetr import RFDETR
    except ImportError as exc:
        raise RuntimeError(
            'RF-DETR is required for --postcheck; install the project "training" extra'
        ) from exc

    try:
        loaded = RFDETR.from_checkpoint(str(path), trust_checkpoint=False, device="cpu")
    except Exception as exc:
        raise CheckpointConversionError(
            f"RFDETR.from_checkpoint could not load the converted file: {exc}"
        ) from exc

    actual_model_name = type(loaded).__name__
    if actual_model_name != expected_model_name:
        raise CheckpointConversionError(
            "Postcheck constructed the wrong RF-DETR variant: "
            f"expected {expected_model_name}, got {actual_model_name}"
        )
    actual_class_names = list(getattr(loaded, "class_names", []))
    if actual_class_names != expected_class_names:
        raise CheckpointConversionError(
            "Postcheck class names do not match training_config.json: "
            f"expected {expected_class_names}, got {actual_class_names}"
        )

    loaded_state = _model_state_dict_from_facade(loaded)
    expected_keys = set(expected_shapes)
    loaded_keys = set(loaded_state)
    shared_keys = expected_keys & loaded_keys
    source_coverage = len(shared_keys) / len(expected_keys)
    target_coverage = len(shared_keys) / len(loaded_keys)
    if (
        source_coverage < _MIN_POSTCHECK_KEY_COVERAGE
        or target_coverage < _MIN_POSTCHECK_KEY_COVERAGE
    ):
        raise CheckpointConversionError(
            "Postcheck model-key coverage is too low: "
            f"source={source_coverage:.1%}, target={target_coverage:.1%}; "
            f"required at least {_MIN_POSTCHECK_KEY_COVERAGE:.0%} in both directions"
        )

    shape_mismatches = [
        key
        for key in shared_keys
        if tuple(getattr(loaded_state[key], "shape", ())) != expected_shapes[key]
    ]
    if shape_mismatches:
        sample = ", ".join(sorted(shape_mismatches)[:5])
        raise CheckpointConversionError(
            f"Postcheck found {len(shape_mismatches)} tensor shape mismatch(es): {sample}"
        )

    return {
        "status": "passed",
        "constructed_model": actual_model_name,
        "source_key_coverage": source_coverage,
        "target_key_coverage": target_coverage,
    }


def convert_checkpoint(
    checkpoint_path: Path,
    *,
    output_path: Path | None = None,
    overwrite: bool = False,
    postcheck: bool = False,
) -> dict[str, Any]:
    source = checkpoint_path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Lightning checkpoint does not exist: {source}")
    if source.suffix.lower() != ".ckpt":
        raise CheckpointConversionError(f"Input must be a PyTorch Lightning .ckpt file: {source}")

    destination = (
        output_path.expanduser().resolve()
        if output_path is not None
        else source.with_suffix(".pth")
    )
    if destination.suffix.lower() != ".pth":
        raise CheckpointConversionError(f"Output must use a .pth suffix: {destination}")
    if destination == source:
        raise CheckpointConversionError("Input and output paths must be different")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Destination already exists (use --overwrite to replace it): {destination}"
        )

    config_path = source.parent / "training_config.json"
    train_config, model_config, model_name, class_names = _load_training_config(config_path)
    source_sha256 = _sha256_file(source)
    torch_module = _import_torch()
    try:
        checkpoint = torch_module.load(
            source,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise CheckpointConversionError(
            "Safe CPU loading of the Lightning checkpoint failed; the converter will "
            f"not fall back to unsafe pickle loading: {exc}"
        ) from exc
    if not isinstance(checkpoint, Mapping):
        raise CheckpointConversionError("Lightning checkpoint root must be a mapping")

    model_state, coverage = _extract_model_state(checkpoint, torch_module)
    expected_classes = len(class_names) + 1  # RF-DETR includes the no-object logit.
    if (tuple(model_state["class_embed.bias"].shape) != (expected_classes,)
            or len(model_state["class_embed.weight"].shape) != 2
            or model_state["class_embed.weight"].shape[0] != expected_classes):
        raise CheckpointConversionError(
            "Detection-head dimensions do not match adjacent training_config.json classes"
        )
    epoch = _require_non_negative_int(checkpoint.get("epoch"), "epoch")
    global_step = _require_non_negative_int(checkpoint.get("global_step"), "global_step")
    version = _rfdetr_version()
    payload = {
        "model": model_state,
        "args": train_config,
        "epoch": epoch,
        "global_step": global_step,
        "model_config": model_config,
        "model_name": model_name,
        "rfdetr_version": version,
        "converted_from_sha256": source_sha256,
        "training_config_sha256": _sha256_file(config_path),
    }
    expected_shapes = {key: tuple(value.shape) for key, value in model_state.items()}
    postcheck_result = _atomic_torch_save(
        payload,
        destination,
        torch_module=torch_module,
        overwrite=overwrite,
        postcheck=(
            lambda staged: _postcheck_deployable_checkpoint(
                staged,
                expected_shapes=expected_shapes,
                expected_model_name=model_name,
                expected_class_names=class_names,
            )
        ) if postcheck else None,
    )

    result: dict[str, Any] = {
        "source_checkpoint": str(source),
        "source_sha256": source_sha256,
        "training_config": str(config_path),
        "training_config_sha256": _sha256_file(config_path),
        "output_checkpoint": str(destination),
        "output_sha256": _sha256_file(destination),
        "epoch": epoch,
        "global_step": global_step,
        "model_name": model_name,
        "class_names": class_names,
        "rfdetr_version": version,
        **coverage,
        "postcheck": postcheck_result,
    }
    return result


def main() -> int:
    args = _parser().parse_args()
    try:
        summary = convert_checkpoint(
            args.checkpoint,
            output_path=args.output,
            overwrite=args.overwrite,
            postcheck=args.postcheck,
        )
    except (CheckpointConversionError, FileNotFoundError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Conversion blocked: {exc}") from None
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
