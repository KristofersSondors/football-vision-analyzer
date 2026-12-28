from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from football_vision.training import (
    BALL_CATEGORIES,
    FOOTBALL_ROLE_CATEGORIES,
    validate_coco_file,
    validate_split_registry,
)
from football_vision.training.balanced_sampling import balanced_training
from football_vision.training.integrity import verify_frozen_dataset
from football_vision.training.native_context import native_context_training

_PRIMARY_VALIDATION_METRICS = (
    "val/mAP_50_95",
    "val/mAP_50",
    "val/mAP_75",
    "val/mAR",
    "val/precision",
    "val/recall",
    "val/F1",
)
_CHECKPOINT_SUFFIXES = frozenset({".ckpt", ".pth", ".pt", ".safetensors"})


def _configure_console_output() -> None:
    """Prevent Windows code pages from crashing Unicode-rich training output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a reviewed RF-DETR football model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate all splits without training"
    )
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    task = config.get("task", "roles")
    categories = BALL_CATEGORIES if task == "ball" else FOOTBALL_ROLE_CATEGORIES
    if task not in {"roles", "ball"}:
        raise ValueError("task must be either 'roles' or 'ball'")
    expected = [item["name"] for item in categories]
    if config.get("class_names") != expected:
        raise ValueError(f"class_names must be exactly {expected}")
    if config.get("model") != "small":
        raise ValueError("Only the reviewed RF-DETR Small experiment is supported")
    device = config.get("device", "cuda")
    if not isinstance(device, str) or not device:
        raise TypeError("device must be a non-empty string")
    resolution = config.get("resolution", 512)
    if (
        not isinstance(resolution, int)
        or isinstance(resolution, bool)
        or resolution < 32
        or resolution % 32
    ):
        raise ValueError("resolution must be a positive multiple of 32")
    model_init = config.get("model_init", {})
    if not isinstance(model_init, dict):
        raise TypeError("model_init must be a JSON object")
    unsupported_model_options = set(model_init) - {"gradient_checkpointing"}
    if unsupported_model_options:
        raise ValueError(
            "Unsupported model_init options: "
            + ", ".join(sorted(unsupported_model_options))
        )
    if "gradient_checkpointing" in model_init and not isinstance(
        model_init["gradient_checkpointing"], bool
    ):
        raise TypeError("model_init.gradient_checkpointing must be true or false")
    if not isinstance(config.get("run_test", False), bool):
        raise TypeError("run_test must be true or false")
    for key in ("epochs", "batch_size", "grad_accum_steps"):
        value = config.get(key, 1)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    seed = config.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    config["seed"] = seed
    checkpoint = config.get("initial_checkpoint")
    digest = config.get("initial_checkpoint_sha256")
    if (checkpoint is None) != (digest is None):
        raise ValueError("initial_checkpoint and initial_checkpoint_sha256 must be provided together")
    if checkpoint is not None:
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError("initial_checkpoint must be a local checkpoint path")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError("initial_checkpoint_sha256 must be a lowercase SHA-256")
        if config.get("resume"):
            raise ValueError("initial_checkpoint fine-tuning and resume are mutually exclusive")
    return config


def _find_project_root(config_path: Path) -> Path:
    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _resolve_project_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _model_init_args(config: dict[str, Any]) -> dict[str, Any]:
    options = dict(config.get("model_init", {}))
    options["device"] = config.get("device", "cuda")
    options["resolution"] = config.get("resolution", 512)
    if config.get("initial_checkpoint"):
        options["pretrain_weights"] = config["initial_checkpoint"]
        options["num_classes"] = len(config["class_names"])
    return options


def _training_args(
    config: dict[str, Any], *, dataset_dir: Path, output_dir: Path
) -> dict[str, Any]:
    metadata_keys = {
        "device",
        "model",
        "model_init",
        "resolution",
        "split_registry",
        "task",
        "initial_checkpoint",
        "initial_checkpoint_sha256",
        "experiment",
        "balanced_sampling",
        "native_context_crops",
    }
    train_args = {key: value for key, value in config.items() if key not in metadata_keys}
    train_args["dataset_dir"] = str(dataset_dir)
    train_args["output_dir"] = str(output_dir)
    train_args["notes"] = {
        "project": "Football Vision Analyzer",
        "classes": config["class_names"],
        "task": config.get("task", "roles"),
        "experiment": config.get("experiment"),
        "initial_checkpoint_sha256": config.get("initial_checkpoint_sha256"),
        "exclusion_policy": (
            "boots, socks, lines, ads, and other ball look-alikes are negatives"
            if config.get("task") == "ball"
            else "staff are not a model class; annotate as ignore/exclude"
        ),
    }
    return train_args


def _check_training_preflight(config: dict[str, Any], output_dir: Path) -> None:
    if importlib.util.find_spec("pytorch_lightning") is None:
        raise RuntimeError(
            'RF-DETR training dependencies are missing; install the project "training" extra'
        )
    if config.get("device", "cuda").startswith("cuda"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for RF-DETR training") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training was requested, but no CUDA GPU is available")
    resume = config.get("resume")
    if resume and (not Path(resume).is_file() or Path(resume).suffix != ".ckpt"):
        raise ValueError("resume requires an existing full Lightning .ckpt file")
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise ValueError(
            f"Training output directory is not empty: {output_dir}. "
            "Choose a new output directory or configure an explicit resume checkpoint."
        )


def _validate_initial_checkpoint(config: dict[str, Any]) -> None:
    path_value = config.get("initial_checkpoint")
    if not path_value:
        return
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Initial checkpoint does not exist: {path}")
    if _sha256_file(path) != config["initial_checkpoint_sha256"]:
        raise ValueError("Initial checkpoint SHA-256 mismatch")
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("args", {}).get("class_names") != config["class_names"]:
        raise ValueError("Initial checkpoint class names do not match this training task")
    if checkpoint.get("model_name") not in {"rf-detr-small", "rfdetr-small", "RFDETRSmall"}:
        raise ValueError("Initial checkpoint is not an identified RF-DETR Small model")
    model_state = checkpoint.get("model", {})
    head = model_state.get("class_embed.weight")
    if head is None or head.shape[0] != len(config["class_names"]) + 1:
        raise ValueError("Initial checkpoint detection-head shape does not match classes")


def _runtime_versions() -> dict[str, Any]:
    result: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("rfdetr", "torch", "torchvision", "pytorch-lightning", "numpy", "opencv-python"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _write_run_manifest(
    path: Path,
    *,
    config_path: Path,
    config: dict[str, Any],
    summaries: dict[str, dict[str, int]],
    dataset_dir: Path,
    integrity: dict[str, Any] | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "initialized",
        "created_at": datetime.now(UTC).isoformat(),
        "config_file": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "resolved_config": config,
        "runtime_versions": _runtime_versions(),
        "training_script_sha256": _sha256_file(Path(__file__)),
        "dataset_dir": str(dataset_dir),
        "model_init": _model_init_args(config),
        "splits": summaries,
        "dataset_integrity": integrity,
    }
    existing_manifest = path / "run-manifest.json"
    if existing_manifest.exists():
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        manifest["previous_attempts"] = [
            *previous.pop("previous_attempts", []), previous,
        ]
    (path / "run-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _parse_finite_number(value: str | None) -> int | float | None:
    if value is None or not value.strip():
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _summarize_validation_metrics(metrics_path: Path) -> dict[str, Any] | None:
    """Return concise, higher-is-better validation scores from Lightning CSV logs."""
    try:
        with metrics_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if not fieldnames:
                return None
            score_columns = [
                key for key in _PRIMARY_VALIDATION_METRICS if key in fieldnames
            ]
            score_columns.extend(
                sorted(
                    key
                    for key in fieldnames
                    if key.startswith("val/AP/") and key not in score_columns
                )
            )
            if not score_columns:
                return None

            validation_rows: list[dict[str, Any]] = []
            for raw_row in reader:
                scores = {
                    key: parsed
                    for key in score_columns
                    if (parsed := _parse_finite_number(raw_row.get(key))) is not None
                }
                if not scores:
                    continue
                row: dict[str, Any] = {"values": scores}
                for context_key in ("epoch", "step"):
                    context_value = _parse_finite_number(raw_row.get(context_key))
                    if context_value is not None:
                        row[context_key] = context_value
                validation_rows.append(row)
    except (OSError, UnicodeError, csv.Error):
        return None

    if not validation_rows:
        return None

    best: dict[str, dict[str, int | float]] = {}
    for metric in score_columns:
        candidates = [row for row in validation_rows if metric in row["values"]]
        if not candidates:
            continue
        best_row = max(candidates, key=lambda row: row["values"][metric])
        record: dict[str, int | float] = {"value": best_row["values"][metric]}
        for context_key in ("epoch", "step"):
            if context_key in best_row:
                record[context_key] = best_row[context_key]
        best[metric] = record

    return {
        "source_file": metrics_path.name,
        "validation_rows": len(validation_rows),
        "final": validation_rows[-1],
        "best": best,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_records(output_dir: Path) -> list[dict[str, Any]]:
    checkpoints = sorted(
        (
            path
            for path in output_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _CHECKPOINT_SUFFIXES
        ),
        key=lambda path: path.relative_to(output_dir).as_posix(),
    )
    return [
        {
            "filename": path.name,
            "relative_path": path.relative_to(output_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in checkpoints
    ]


def _update_run_manifest(
    output_dir: Path,
    *,
    status: str,
    error: BaseException | None = None,
    training_duration_seconds: float | None = None,
) -> None:
    manifest_path = output_dir / "run-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = status
    manifest[f"{status}_at"] = datetime.now(UTC).isoformat()
    if error is not None:
        manifest["error_type"] = type(error).__name__
        manifest["error"] = str(error)
    if status == "completed":
        if training_duration_seconds is not None:
            manifest["training_duration_seconds"] = round(
                training_duration_seconds, 3
            )
        metrics = _summarize_validation_metrics(output_dir / "metrics.csv")
        if metrics is not None:
            manifest["validation_metrics"] = metrics
        manifest["checkpoints"] = _checkpoint_records(output_dir)
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)


def _validate_dataset_splits(
    dataset_dir: Path, *, task: str, run_test: bool
) -> dict[str, dict[str, int]]:
    required_splits = ("train", "valid", "test") if run_test else ("train", "valid")
    summaries: dict[str, dict[str, int]] = {}
    for split in required_splits:
        annotation_path = dataset_dir / split / "_annotations.coco.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Reviewed {split} split is missing: {annotation_path}. "
                "Finish annotation review and prepare the RF-DETR dataset first."
            )
        summaries[split] = validate_coco_file(
            annotation_path, require_reviewed=True, task=task
        )
    return summaries


def main() -> int:
    _configure_console_output()
    args = _parser().parse_args()
    config_path = args.config.resolve()
    config = _load_config(config_path)
    project_root = _find_project_root(config_path)
    task = config.get("task", "roles")
    dataset_dir = _resolve_project_path(config["dataset_dir"], project_root)
    if not config.get("split_registry"):
        raise ValueError("Training requires a split_registry and a frozen dataset ledger")
    registry_path = _resolve_project_path(config["split_registry"], project_root)
    validate_split_registry(registry_path, expected_task=task)
    summaries = _validate_dataset_splits(
        dataset_dir,
        task=task,
        run_test=config.get("run_test", False),
    )
    integrity = verify_frozen_dataset(
        dataset_dir,
        registry_path=registry_path,
        project_root=project_root,
        task=task,
        splits=tuple(summaries),
    )
    for key in ("initial_checkpoint", "resume"):
        if config.get(key):
            config[key] = str(_resolve_project_path(config[key], project_root))
    _validate_initial_checkpoint(config)
    print(json.dumps(summaries, indent=2))
    print(json.dumps({"dataset_integrity": integrity}, indent=2))
    if args.validate_only:
        return 0

    output_dir = _resolve_project_path(config["output_dir"], project_root)
    _check_training_preflight(config, output_dir)

    try:
        from rfdetr import RFDETRSmall
    except ImportError as exc:
        raise RuntimeError(
            'RF-DETR training import failed; install the project "training" extra or '
            f'fix the reported dependency: {exc}'
        ) from exc

    _write_run_manifest(
        output_dir,
        config_path=config_path,
        config=config,
        summaries=summaries,
        dataset_dir=dataset_dir,
        integrity=integrity,
    )
    training_started: float | None = None
    try:
        from pytorch_lightning import seed_everything

        # Seed before model/head construction, not only when Trainer.fit begins.
        seed_everything(config["seed"], workers=True)
        model = RFDETRSmall(**_model_init_args(config))
        training_started = time.perf_counter()
        with (
            balanced_training(config, project_root=project_root, dataset_dir=dataset_dir),
            native_context_training(config, output_dir=output_dir),
        ):
            model.train(**_training_args(config, dataset_dir=dataset_dir, output_dir=output_dir))
    except Exception as exc:
        _update_run_manifest(output_dir, status="failed", error=exc)
        raise
    except KeyboardInterrupt as exc:
        _update_run_manifest(output_dir, status="interrupted", error=exc)
        raise
    training_duration_seconds = (
        time.perf_counter() - training_started if training_started is not None else None
    )
    _update_run_manifest(
        output_dir,
        status="completed",
        training_duration_seconds=training_duration_seconds,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Training blocked: {exc}") from None
