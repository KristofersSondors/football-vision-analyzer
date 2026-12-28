"""Actual identity-switch comparison after matched native/quality visual training."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
import train_tiny_overlap_players as training
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates
from benchmark_spatial_player_tracking import input_batches
from benchmark_sportsreid_players import check_plan as sports_plan
from benchmark_sportsreid_players import load_features as original_features

from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bytetrack_contrastive import ContrastiveGateConfig
from football_vision.tracking.quality_queries import QualityQueryByteTrack
from football_vision.tracking.sportsreid import load_sports_backend

ROOT = training.ROOT
OUT = training.OUT / "runtime"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    parent = training.checked_plan()
    result = json.loads((training.OUT / "comparison.json").read_text())
    if json.loads((training.OUT / "status.json").read_text())["status"] != "completed":
        raise ValueError("Both fixed-final visual arms must finish first")
    original = sports_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/quality_queries.py",
        ROOT / "src/football_vision/tracking/bytetrack_contrastive.py",
        ROOT / "src/football_vision/tracking/spatial_visibility.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    models = {"original": {"weights": parent["weights"], "sha256": parent["weights_sha256"]}}
    models.update(
        {
            arm: {"weights": spec["weights"], "sha256": spec["weights_sha256"]}
            for arm, spec in result["arms"].items()
        }
    )
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": original["sources"],
            "inputs": original["inputs"],
            "controls": original["controls"],
            "models": models,
            "training_result_sha256": sha256_file(training.OUT / "comparison.json"),
            "source_sha256": hashes,
            "arms": {
                f"{model}-{mode}": {
                    "model": model,
                    "gate": asdict(ContrastiveGateConfig(mode=mode)),
                }
                for model in models
                for mode in ["veto", "rank"]
            },
            "selection": parent["selection"]
            + " Quality-query policy is identical in original/native/quality models: queries>=20px and max-other-IoA<=.5 with >=2 clear bands, but reference bank remains old>=28px/.15 clean-only. Weak competing geometry edges only, no births from rejected sources, no score/coordinate changes or future evidence. Both trained arms screened regardless of retrieval result. Quality arm additionally must not regress against same-mode native control. Highest eligible macroIDF1, ties fewer summed switches, then veto.",
            "fresh_if_passes": original["fresh_if_passes"],
            "limits": parent["limits"]
            + " New query admission is a runtime control change and is shared across all three models, not silently attributed to training. Original model control can be informative but is not a trained replacement candidate.",
        },
    )


def checked_plan():
    training.checked_plan()
    sports_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(training.OUT / "comparison.json") != plan["training_result_sha256"]:
        raise ValueError("Fixed training result changed")
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Tiny/partial runtime code changed after lock")
    for model in plan["models"].values():
        if sha256_file(Path(model["weights"])) != model["sha256"]:
            raise ValueError("Visual model changed")
    return plan


def acquire(plan):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    for model in ["native-control", "quality-aware"]:
        weights = plan["models"][model]
        backend = load_sports_backend(
            weights=Path(weights["weights"]),
            expected_sha256=weights["sha256"],
            dependency_root=ROOT / "outputs/dependencies",
        )
        for name, spec in plan["sources"].items():
            folder = target / model / name
            folder.mkdir(parents=True)
            batches = input_batches(plan, name)
            capture = cv2.VideoCapture(spec["video"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
            values, order = {}, {}
            try:
                for frame, batch in batches.items():
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Visual runtime source alignment failed")
                    boxes = np.asarray(
                        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                    ).reshape(-1, 4)
                    features = (
                        backend.get_features(boxes, image)
                        if batch
                        else np.empty((0, 512), np.float32)
                    )
                    if features.shape != (len(batch), 512) or not np.isfinite(features).all():
                        raise ValueError("Invalid row-aligned visual model descriptors")
                    values[str(frame)] = features.astype(np.float32)
                    order[str(frame)] = [d.detection_id for d in batch]
                    if (frame - spec["start"]) % 200 == 0:
                        print(
                            "Visual runtime features",
                            model,
                            name,
                            frame - spec["start"],
                            "/750",
                            flush=True,
                        )
            finally:
                capture.release()
            np.savez_compressed(folder / "embeddings.npz", **values)
            write_json(folder / "row-order.json", order)
            write_json(
                folder / "manifest.json",
                {
                    "features_sha256": sha256_file(folder / "embeddings.npz"),
                    "order_sha256": sha256_file(folder / "row-order.json"),
                    "weights_sha256": weights["sha256"],
                    "rows": sum(len(v) for v in values.values()),
                },
            )
        del backend


def load_features(model, name, batches):
    if model == "original":
        return original_features("sports", name, batches)
    folder = OUT / "features" / model / name
    record = json.loads((folder / "manifest.json").read_text())
    if (
        sha256_file(folder / "embeddings.npz") != record["features_sha256"]
        or sha256_file(folder / "row-order.json") != record["order_sha256"]
    ):
        raise ValueError("Trained visual features changed")
    order = json.loads((folder / "row-order.json").read_text())
    if order != {str(f): [d.detection_id for d in batch] for f, batch in batches.items()}:
        raise ValueError("Trained model rows no longer align")
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        return {int(f): data[f].copy() for f in data.files}


def run_arm(name, spec, batches, features, settings):
    tracker = QualityQueryByteTrack(
        load_config(ROOT / spec["config"]).tracking,
        frame_rate=25,
        image_size=(3840, 1906) if name.startswith("night") else (4096, 1080),
        gate=ContrastiveGateConfig(**settings["gate"]),
    )
    result = []
    for frame, batch in batches.items():
        output = tracker.update(batch, timestamp_seconds=frame / 25, embeddings=features[frame])
        sources = {d.detection_id: d for d in batch}
        if any(
            replace(d, track_id=sources[d.detection_id].track_id) != sources[d.detection_id]
            for d in output
        ):
            raise ValueError("Trained tracker modified a measured field")
        result.extend(output)
    return result, {
        "modified_edges": tracker.modified_edges,
        "quality_query_rows": tracker.quality_query_rows,
        "clean_reference_updates": tracker.clean_updates,
    }


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    causal = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = input_batches(plan, name)
        features = {model: load_features(model, name, batches) for model in plan["models"]}
        off, _ = run_arm(
            name,
            spec,
            batches,
            features["original"],
            {"gate": asdict(ContrastiveGateConfig(mode="off"))},
        )
        if off != read_rows(Path(plan["inputs"][name]["forward"]["path"])):
            raise ValueError("Off visual gate did not reproduce causal tracking")
        results, audits = {}, {}
        for arm, settings in plan["arms"].items():
            results[arm], audits[arm] = run_arm(
                name, spec, batches, features[settings["model"]], settings
            )
            (folder / (arm + ".jsonl")).write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in results[arm])
            )
            write_json(folder / (arm + "-audit.json"), audits[arm])
        frames = list(batches)
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, predictions in results.items():
            value = evaluate_identities(
                predictions, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value.update(guards_vs_causal=gates(causal["clips"][name]["0"], value), **audits[arm])
            metrics[arm] = value
            print(
                "TINY/PARTIAL TRACKING",
                name,
                arm,
                {
                    k: value[k]
                    for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP", "modified_edges"]
                },
                flush=True,
            )
        for model in ["native-control", "quality-aware"]:
            for mode in ["veto", "rank"]:
                metrics[f"{model}-{mode}"]["guards_vs_original"] = gates(
                    metrics[f"original-{mode}"], metrics[f"{model}-{mode}"]
                )
                if model == "quality-aware":
                    metrics[f"{model}-{mode}"]["guards_vs_native"] = gates(
                        metrics[f"native-control-{mode}"], metrics[f"{model}-{mode}"]
                    )
        report["clips"][name] = metrics
    passing, aggregate = [], {}
    for arm in plan["arms"]:
        values = [r[arm] for r in report["clips"].values()]
        aggregate[arm] = {
            "macro_IDF1": float(np.mean([v["IDF1"] for v in values])),
            "sum_IDSW": sum(v["IDSW"] for v in values),
        }
        guards = [g for value in values for key, g in value.items() if key.startswith("guards_")]
        safe = all(all(g.values()) for g in guards)
        fewer_switches = aggregate[arm]["sum_IDSW"] <= 0.9 * causal["aggregate"]["0"]["sum_IDSW"]
        if (
            not arm.startswith("original")
            and safe
            and fewer_switches
            and sum(v["modified_edges"] for v in values) > 0
        ):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing,
            key=lambda a: (
                aggregate[a]["macro_IDF1"],
                -aggregate[a]["sum_IDSW"],
                a.endswith("veto"),
            ),
            default=None,
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("TRAINED CANDIDATE FOR NEW TIME", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        plan = checked_plan()
        {"acquire": acquire, "screen": screen}[stage](plan)
