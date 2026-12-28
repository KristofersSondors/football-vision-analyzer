"""Runtime gate for a prospectively selected spatial descriptor, no default mutation."""

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pilot_spatial_player_reid as pilot
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import gates
from benchmark_sportsreid_players import OUT as SPORTS
from benchmark_sportsreid_players import check_plan as sports_plan
from benchmark_sportsreid_players import load_features as sports_features

from football_vision.common.detection_cache import read_detection_batches
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.reid_experiment import DescriptorExperimentTracker
from football_vision.tracking.spatial_reid import SpatialDescriptorHead, spatial_pools

ROOT = pilot.ROOT
OUT = pilot.OUT / "runtime"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    parent = pilot.checked_plan()
    result = json.loads((pilot.OUT / "comparison.json").read_text())
    if result["selected_for_runtime"] is None:
        raise ValueError("Spatial retrieval screen failed; do not consume dense runtime inference")
    original = sports_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/spatial_reid.py",
        ROOT / "src/football_vision/tracking/reid_experiment.py",
        ROOT / "src/football_vision/tracking/boxmot_reid.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": original["sources"],
            "inputs": original["inputs"],
            "controls": original["controls"],
            "selected_descriptor": result["selected_for_runtime"],
            "regional_checkpoint": result["weights"],
            "regional_checkpoint_sha256": result["weights_sha256"],
            "sports_comparison_sha256": sha256_file(SPORTS / "screen/comparison.json"),
            "parent_result_sha256": sha256_file(pilot.OUT / "comparison.json"),
            "arms": {"spatial-025": 0.25, "spatial-040": 0.40},
            "source_sha256": hashes,
            "selection": parent["selection"],
            "fresh_if_passes": original["fresh_if_passes"],
            "limits": parent["limits"]
            + " Existing >=.35 player inputs are explicitly retained to reproduce historical source row order. External descriptor only, no lazy encoder, no box changes or hidden-player guesses.",
        },
    )


def checked_plan():
    parent = pilot.checked_plan()
    sports_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Runtime code changed after lock")
    if (
        sha256_file(pilot.OUT / "comparison.json") != plan["parent_result_sha256"]
        or sha256_file(SPORTS / "screen/comparison.json") != plan["sports_comparison_sha256"]
    ):
        raise ValueError("Selection/control result changed")
    if sha256_file(Path(plan["regional_checkpoint"])) != plan["regional_checkpoint_sha256"]:
        raise ValueError("Regional training checkpoint changed")
    return parent, plan


def input_batches(plan, name):
    batches = read_detection_batches(Path(plan["inputs"][name]["batches"]["path"]))
    return {
        f: [d for d in batch if d.label == "player" and d.confidence >= 0.35]
        for f, batch in batches.items()
    }


def regional_head(backend, plan):
    head = SpatialDescriptorHead(backend.model.fc).cuda().eval()
    if plan["selected_descriptor"] == "spatial-trained":
        checkpoint = torch.load(
            plan["regional_checkpoint"], map_location="cuda:0", weights_only=True
        )
        head.load_state_dict(checkpoint["state_dict"], strict=True)
    return head


def acquire(parent, plan):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = pilot.previous.backend_for(parent)
    head = regional_head(backend, plan)
    mode = "raw" if plan["selected_descriptor"] == "spatial-raw" else "signed"
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = input_batches(plan, name)
        original = sports_features("sports", name, batches)
        capture = cv2.VideoCapture(spec["video"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
        values, order, maximum = {}, {}, 0.0
        started = time.perf_counter()
        try:
            for frame, batch in batches.items():
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Spatial runtime source alignment failed")
                boxes = np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], dtype=np.float32
                ).reshape(-1, 4)
                if batch:
                    with torch.inference_mode():
                        global_values, parts = spatial_pools(
                            backend.model.forward_features(backend.get_crops(boxes, image))
                        )
                        control = head(global_values, parts, mode="global").cpu().numpy()
                        encoded = head(global_values, parts, mode=mode).cpu().numpy()
                    error = float(np.max(np.abs(control - original[frame])))
                    maximum = max(maximum, error)
                    if not np.allclose(control, original[frame], atol=1e-5, rtol=1e-5):
                        raise ValueError("New runtime extraction changed the frozen global control")
                else:
                    encoded = np.empty((0, 2560), np.float32)
                values[str(frame)] = encoded
                order[str(frame)] = [d.detection_id for d in batch]
                if (frame - spec["start"]) % 150 == 0:
                    print(
                        "Spatial runtime features", name, frame - spec["start"], "/750", flush=True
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
                "global_control_max_difference": maximum,
                "observations": sum(len(v) for v in values.values()),
                "source_seconds": time.perf_counter() - started,
                "dimension": 2560,
            },
        )


def features_for(name, batches):
    folder = OUT / "features" / name
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        sha256_file(folder / "embeddings.npz") != manifest["features_sha256"]
        or sha256_file(folder / "row-order.json") != manifest["order_sha256"]
    ):
        raise ValueError("Spatial runtime descriptor cache changed")
    order = json.loads((folder / "row-order.json").read_text())
    if order != {str(f): [d.detection_id for d in batch] for f, batch in batches.items()}:
        raise ValueError("Spatial descriptors no longer align with source detection order")
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        return {int(f): data[f].copy() for f in data.files}


def run_arm(batches, features, threshold, weights):
    tracker = DescriptorExperimentTracker(
        dependency_root=ROOT / "outputs/dependencies",
        weights=weights,
        appearance_threshold=threshold,
    )
    output = []
    for frame, batch in batches.items():
        result = tracker.update(batch, timestamp_seconds=frame / 25, embeddings=features[frame])
        measured = {d.detection_id: d for d in batch}
        if any(
            replace(d, track_id=measured[d.detection_id].track_id) != measured[d.detection_id]
            for d in result
        ):
            raise ValueError("Spatial association changed a measured field")
        output.extend(result)
    if tracker._tracker._reid_encoder is not None:
        raise ValueError("Unintended encoder fallback")
    return output


def screen(parent, plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    baseline = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    sports = json.loads((SPORTS / "screen/comparison.json").read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = input_batches(plan, name)
        features = features_for(name, batches)
        results = {
            arm: run_arm(batches, features, threshold, Path(parent["weights"]))
            for arm, threshold in plan["arms"].items()
        }
        for arm, rows in results.items():
            (folder / (arm + ".jsonl")).write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
        frames = list(batches)
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, rows in results.items():
            value = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value["guards_vs_causal"] = gates(baseline["clips"][name]["0"], value)
            value["guards_vs_sports"] = gates(
                sports["clips"][name][arm.replace("spatial", "sports")], value
            )
            metrics[arm] = value
            print(
                "SPATIAL TRACKING",
                name,
                arm,
                {k: value[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        report["clips"][name] = metrics
    passing, aggregate = [], {}
    for arm in plan["arms"]:
        values = [r[arm] for r in report["clips"].values()]
        aggregate[arm] = {
            "macro_IDF1": sum(v["IDF1"] for v in values) / len(values),
            "sum_IDSW": sum(v["IDSW"] for v in values),
        }
        safe = all(
            all(v["guards_vs_causal"].values()) and all(v["guards_vs_sports"].values())
            for v in values
        )
        meaningful = (
            aggregate[arm]["macro_IDF1"] >= baseline["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * baseline["aggregate"]["0"]["sum_IDSW"]
        )
        if safe and meaningful:
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing, key=lambda a: (aggregate[a]["macro_IDF1"], a.endswith("025")), default=None
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("SPATIAL CANDIDATE FOR FRESH TIME", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        parent, plan = checked_plan()
        {"acquire": acquire, "screen": screen}[stage](parent, plan)
