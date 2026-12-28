"""Local training supervision. Existing and dashboard-started jobs share one view."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psutil


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_metrics(path: Path) -> dict:
    series, latest, step = [], {}, 0
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                values = {}
                for key, value in row.items():
                    try:
                        number = float(value)
                        if math.isfinite(number):
                            values[key] = number
                    except (TypeError, ValueError):
                        pass
                if not values:
                    continue
                latest.update(values)
                if "step" in values:
                    step = max(step, int(values["step"]) + 1)
                if "val/mAP_50_95" in values:
                    series.append(values)
    except (OSError, csv.Error):
        pass
    return {"latest": latest, "step": step, "validation": series}


def tail(path: Path, limit: int = 18000) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - limit))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


class TrainingDashboard:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.lock = threading.Lock()
        self.children: dict[str, subprocess.Popen] = {}
        self.gpu_cache = (0.0, {})

    def resolve(self, value: str) -> Path:
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Path must stay inside the project")
        return path

    def active_processes(self) -> list[dict]:
        result = []
        for process in psutil.process_iter(["pid", "cmdline", "cwd", "create_time"]):
            try:
                info = process.info
                args = info["cmdline"] or []
                script = next((a for a in args if Path(a).name == "train_rfdetr.py"), None)
                if script is None:
                    continue
                cwd = Path(info["cwd"] or "").resolve()
                if cwd != self.root:
                    continue
                if "--config" in args:
                    config = str((cwd / args[args.index("--config") + 1]).resolve())
                    result.append(
                        {"pid": info["pid"], "config": config, "created": info["create_time"]}
                    )
            except (psutil.Error, OSError, IndexError):
                continue
        return result

    def configurations(self) -> list[dict]:
        result = []
        for path in sorted(
            (self.root / "configs/training").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            cfg = read_json(path)
            if cfg.get("model") != "small" or cfg.get("task") != "ball":
                continue
            try:
                dataset = self.resolve(cfg["dataset_dir"])
                checkpoint = self.resolve(cfg["initial_checkpoint"])
                registry = self.resolve(cfg["split_registry"])
            except (ValueError, KeyError, TypeError):
                continue
            manifest = read_json(dataset / "dataset-manifest.json")
            ready = (
                manifest.get("splits", {}).get("train", {}).get("images", 0) > 0
                and checkpoint.is_file()
                and registry.is_file()
            )
            result.append(
                {
                    "id": path.stem,
                    "name": cfg.get("experiment", {}).get("name", path.stem),
                    "ready": ready,
                    "epochs": cfg.get("epochs", 2),
                    "images": manifest.get("splits", {}).get("train", {}).get("images", 0),
                    "research_only": cfg.get("experiment", {}).get(
                        "noncommercial_research_only", False
                    ),
                    "checkpoint": checkpoint.parent.name,
                }
            )
        return result

    def gpu(self) -> dict:
        if time.monotonic() - self.gpu_cache[0] < 8:
            return self.gpu_cache[1]
        value = {}
        try:
            process = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            fields = process.stdout.strip().splitlines()[0].split(",")
            value = {
                "name": fields[0].strip(),
                "utilization": int(fields[1]),
                "used_mb": int(fields[2]),
                "total_mb": int(fields[3]),
            }
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
        self.gpu_cache = (time.monotonic(), value)
        return value

    def snapshot(self) -> dict:
        active = self.active_processes()
        active_configs = {p["config"] for p in active}
        runs = []
        manifests = list((self.root / "models/checkpoints").glob("*/run-manifest.json"))
        runs_dir = self.root / "outputs/training-dashboard/runs"
        launches = {
            str(self.resolve(v["output_dir"])): v
            for p in runs_dir.glob("*.json")
            if (v := read_json(p)) and v.get("output_dir")
        }
        outputs = {p.parent for p in manifests} | {Path(p) for p in launches}
        for output in outputs:
            manifest = read_json(output / "run-manifest.json")
            launch = launches.get(str(output), {})
            cfg = manifest.get("resolved_config") or read_json(
                Path(launch.get("config_file", "missing"))
            )
            if not cfg:
                continue
            config_file = manifest.get("config_file", launch.get("config_file", ""))
            alive = config_file in active_configs
            metrics = read_metrics(output / "metrics.csv")
            state = manifest.get("status", "starting")
            if alive and state not in ("completed", "failed", "interrupted"):
                state = "training" if metrics["step"] else "preparing"
            elif not alive and state in ("initialized", "starting"):
                state = "interrupted"
            epochs = cfg.get("epochs", 2)
            count = manifest.get("splits", {}).get("train", {}).get("images", 0)
            if not count:
                count = (
                    read_json(self.resolve(cfg["dataset_dir"]) / "dataset-manifest.json")
                    .get("splits", {})
                    .get("train", {})
                    .get("images", 0)
                )
            per_epoch = math.ceil(
                math.ceil(count / cfg.get("batch_size", 1)) / cfg.get("grad_accum_steps", 1)
            )
            sample_budget = cfg.get("balanced_sampling", {}).get("samples_per_epoch")
            if type(sample_budget) is int and sample_budget > 0:
                per_epoch = math.ceil(sample_budget / (cfg.get("batch_size", 1) * cfg.get("grad_accum_steps", 1)))
            total = per_epoch * epochs
            fraction = min(metrics["step"] / total, 0.999) if total else 0
            if state == "completed":
                fraction = 1
            created = manifest.get("created_at", launch.get("created_at", ""))
            elapsed = None
            try:
                ended = (
                    manifest.get("completed_at")
                    or manifest.get("failed_at")
                    or manifest.get("interrupted_at")
                )
                finish = datetime.fromisoformat(ended) if ended else datetime.now(UTC)
                elapsed = max(0, (finish - datetime.fromisoformat(created)).total_seconds())
            except ValueError:
                pass
            eta = (
                elapsed * (1 - fraction) / fraction
                if elapsed and fraction > 0.05 and alive
                else None
            )
            experiment_name = cfg.get("experiment", {}).get("name", output.name)
            legacy_logs = self.root / "outputs/training-experiments" / experiment_name
            logs = Path(launch["log_dir"]) if launch.get("log_dir") else legacy_logs
            checkpoints = [
                {"name": p.name, "mb": round(p.stat().st_size / 1048576, 1)}
                for p in output.glob("*")
                if p.suffix in {".pth", ".ckpt"}
            ]
            runs.append(
                {
                    "id": output.name,
                    "name": experiment_name,
                    "status": state,
                    "active": alive,
                    "created_at": created,
                    "progress": fraction,
                    "epoch": min(epochs, int(metrics["latest"].get("epoch", 0)) + 1),
                    "epochs": epochs,
                    "images": count,
                    "steps": metrics["step"],
                    "total_steps": total,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta,
                    "metrics": metrics,
                    "checkpoints": checkpoints,
                    "logs": {
                        "output": tail(logs / "train.stdout.log"),
                        "errors": tail(logs / "train.stderr.log"),
                    },
                    "error": manifest.get("error"),
                    "research_only": cfg.get("experiment", {}).get(
                        "noncommercial_research_only", False
                    ),
                }
            )
        runs.sort(key=lambda r: (r["active"], r["created_at"]), reverse=True)
        return {
            "runs": runs,
            "configs": self.configurations(),
            "busy": bool(active),
            "gpu": self.gpu(),
            "updated_at": datetime.now(UTC).isoformat(),
        }

    def start(self, config_id: str, epochs: int) -> dict:
        with self.lock:
            if self.active_processes() or any(p.poll() is None for p in self.children.values()):
                raise ValueError("A training run is already active. Wait for it to finish.")
            if type(epochs) is not int or not 1 <= epochs <= 20:
                raise ValueError("Choose between 1 and 20 epochs.")
            allowed = {c["id"]: c for c in self.configurations()}
            if config_id not in allowed or not allowed[config_id]["ready"]:
                raise ValueError("Choose a prepared training dataset.")
            cfg = read_json(self.root / "configs/training" / f"{config_id}.json")
            # Every click creates a new experiment; existing checkpoints are preserved.
            run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            name = "dashboard-" + run_id
            cfg.update(epochs=epochs, output_dir="models/checkpoints/" + name, run_test=False)
            cfg.pop("resume", None)
            if isinstance(cfg.get("experiment"), dict):
                cfg["experiment"] = {
                    **cfg["experiment"],
                    "name": name,
                    "parent_experiment": allowed[config_id]["name"],
                }
            directory = self.root / "outputs/training-dashboard"
            (directory / "configs").mkdir(parents=True, exist_ok=True)
            (directory / "runs").mkdir(parents=True, exist_ok=True)
            log_dir = directory / "logs" / name
            log_dir.mkdir(parents=True)
            config_path = directory / "configs" / f"{name}.json"
            config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            with (
                (log_dir / "train.stdout.log").open("wb") as stdout,
                (log_dir / "train.stderr.log").open("wb") as stderr,
            ):
                process = subprocess.Popen(
                    [sys.executable, "-u", "scripts/train_rfdetr.py", "--config", str(config_path)],
                    cwd=self.root,
                    stdout=stdout,
                    stderr=stderr,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            self.children[name] = process
            launch = {
                "id": name,
                "pid": process.pid,
                "config_file": str(config_path),
                "output_dir": cfg["output_dir"],
                "log_dir": str(log_dir),
                "created_at": datetime.now(UTC).isoformat(),
            }
            (directory / "runs" / f"{name}.json").write_text(
                json.dumps(launch, indent=2) + "\n", encoding="utf-8"
            )
            return {
                "id": name,
                "message": "Training started. Dataset and checkpoint checks run first.",
            }
