"""Compare a safely imported football encoder with generic descriptors and motion controls."""

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_long_player_lookahead import OUT as LONG
from benchmark_long_player_lookahead import ROOT, locked_plan
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_verified_player_lookahead import OUT as VERIFIED
from prepare_sportsreid_osnet import OUT as PROVENANCE
from run_player_reid_head_pilot import WEIGHTS, load_backend

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    resolve_verified_lookahead,
)
from football_vision.tracking.reid_experiment import DescriptorExperimentTracker
from football_vision.tracking.sportsreid import load_sports_backend

OUT = LONG.parent / "sportsreid-player-comparison-v1"


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    original = locked_plan()
    old = json.loads((VERIFIED / "locked-plan.json").read_text())
    imported = json.loads((PROVENANCE / "tensor-export.json").read_text())
    OUT.mkdir(exist_ok=False)
    plan = {
        "sources": original["sources"],
        "motion": old["motion"],
        "horizons": old["horizons"],
        "verification_arms": old["arms"],
        "association_arms": {
            "botsort-motion": {"encoder": None, "threshold": 0.25},
            "generic-025": {"encoder": "generic", "threshold": 0.25},
            "sports-025": {"encoder": "sports", "threshold": 0.25},
            "generic-040": {"encoder": "generic", "threshold": 0.40},
            "sports-040": {"encoder": "sports", "threshold": 0.40},
        },
        "models": {
            "generic": {"weights": str(WEIGHTS), "sha256": sha256_file(WEIGHTS)},
            "sports": {"weights": imported["export"], "sha256": imported["export_sha256"]},
        },
        "import_receipt_sha256": sha256_file(PROVENANCE / "tensor-export.json"),
        "inputs": {},
        "controls": {},
        "source_sha256": {},
        "selection": "Each clip: nondecreasing IDF1/HOTA, IDSW no worse, TP>=99%, FP<=105% vs causal. "
        "Sports association must additionally not regress against its same-threshold generic control. "
        "Require actual changes and either macro IDF1 gain>=.01 or summed IDSW<=90% vs causal. "
        "Highest macro IDF1 passing; ties lower appearance threshold. Then prospective day4000-4749 "
        "and night3000-3249 confirmation; no automatic global promotion.",
        "fresh_if_passes": [
            {"source": "day-3250-3999", "start": 4000, "stop": 4750},
            {"source": "night-0-749", "start": 3000, "stop": 3250},
        ],
        "hypothesis": "Same frozen detector/NMS/field inputs. BoT-SORT motion/generic/sports share "
        "all settings except explicitly declared descriptor and .25/.40 distance gate. All frame "
        "features externally supplied; no hidden graph/encoder fallback. Sports inference omits final "
        "FC ReLU to match author code. Separately test old positive verification with sports clean views. "
        "No thresholds retuned after scoring. Encoder comparison changes training domain AND capacity.",
        "limits": "Exposed development extensions, not unseen games. Research only; existing optional "
        "BoxMOT AGPL integration, weight deployment permission not assumed. No neural training, "
        "ball/labels/splits/default changes, final118577 and old reserved windows untouched. "
        "Clean-view checks do not recover hidden detections; full association may change admission, "
        "so coverage/FP must be measured rather than assumed preserved.",
    }
    for name in plan["sources"]:
        paths = {
            "batches": LONG / "inputs" / name / "detections.jsonl",
            "forward": LONG / "inputs" / name / "forward.jsonl",
            "clean_lineage": VERIFIED / "features" / f"{name}-lineage.json",
        }
        plan["inputs"][name] = {
            key: {"path": str(path), "sha256": sha256_file(path)} for key, path in paths.items()
        }
    for name, path in {
        "causal": LONG / "screen/comparison.json",
        "adaptive": LONG / "adaptive/screen/comparison.json",
    }.items():
        plan["controls"][name] = {"path": str(path), "sha256": sha256_file(path)}
    files = [
        Path(__file__),
        ROOT / "scripts/prepare_sportsreid_osnet.py",
        ROOT / "src/football_vision/tracking/sportsreid.py",
        ROOT / "src/football_vision/tracking/reid_experiment.py",
        ROOT / "src/football_vision/tracking/boxmot_reid.py",
        ROOT / "src/football_vision/tracking/lookahead_verified.py",
    ]
    for path in files:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        plan["source_sha256"][relative.as_posix()] = sha256_file(path)
    write_json(OUT / "locked-plan.json", plan)


def check_plan():
    locked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Sports comparison code changed after lock")
    for group in [*plan["inputs"].values(), plan["controls"]]:
        for item in group.values():
            if sha256_file(Path(item["path"])) != item["sha256"]:
                raise ValueError("Source observations/control changed")
    for item in plan["models"].values():
        if sha256_file(Path(item["weights"])) != item["sha256"]:
            raise ValueError("Descriptor model changed")
    if sha256_file(PROVENANCE / "tensor-export.json") != plan["import_receipt_sha256"]:
        raise ValueError("Sports model import receipt changed")
    return plan


def encoder_for(plan, encoder):
    if encoder == "generic":
        return load_backend()
    item = plan["models"]["sports"]
    return load_sports_backend(
        weights=Path(item["weights"]),
        expected_sha256=item["sha256"],
        dependency_root=ROOT / "outputs/dependencies",
    )


def acquire(plan):
    target = OUT / "features"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    for encoder in ["generic", "sports"]:
        backend = encoder_for(plan, encoder)
        for name, spec in plan["sources"].items():
            folder = target / encoder / name
            folder.mkdir(parents=True)
            batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
            capture = cv2.VideoCapture(spec["video"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
            values, order, started = {}, {}, time.perf_counter()
            try:
                for frame, batch in batches.items():
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Source-frame alignment failed")
                    boxes = np.asarray(
                        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                    ).reshape(-1, 4)
                    vectors = backend.get_features(boxes, image) if batch else np.empty((0, 512))
                    if vectors.shape != (len(batch), 512) or not np.isfinite(vectors).all():
                        raise ValueError("Invalid row-aligned descriptor cache")
                    if len(batch) and (np.linalg.norm(vectors, axis=1) < 1e-12).any():
                        raise ValueError("Zero descriptor")
                    values[str(frame)] = vectors.astype(np.float32)
                    order[str(frame)] = [d.detection_id for d in batch]
                    if (frame - spec["start"]) % 150 == 0:
                        print(
                            encoder,
                            name,
                            "source frames",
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
                    "input_sha256": plan["inputs"][name]["batches"]["sha256"],
                    "weights_sha256": plan["models"][encoder]["sha256"],
                    "preparation_seconds": time.perf_counter() - started,
                    "frames": len(values),
                    "observations": sum(len(v) for v in values.values()),
                },
            )


def load_features(encoder, name, batches):
    folder = OUT / "features" / encoder / name
    receipt = json.loads((folder / "manifest.json").read_text())
    if (
        sha256_file(folder / "embeddings.npz") != receipt["features_sha256"]
        or sha256_file(folder / "row-order.json") != receipt["order_sha256"]
    ):
        raise ValueError("Neural cache changed")
    order = json.loads((folder / "row-order.json").read_text())
    if order != {str(f): [d.detection_id for d in b] for f, b in batches.items()}:
        raise ValueError("Neural rows no longer align to source detections")
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        return {int(f): data[f].copy() for f in data.files}


def run_association(batches, features, settings, plan):
    encoder = settings["encoder"]
    tracker = DescriptorExperimentTracker(
        dependency_root=ROOT / "outputs/dependencies",
        weights=Path(plan["models"][encoder or "generic"]["weights"]),
        with_reid=encoder is not None,
        appearance_threshold=settings["threshold"],
    )
    output = []
    started = time.perf_counter()
    for frame, batch in batches.items():
        rows = tracker.update(
            batch,
            frame=None,
            timestamp_seconds=frame / 25,
            embeddings=features[frame] if encoder else None,
        )
        sources = {d.detection_id: d for d in batch}
        for d in rows:
            if replace(d, track_id=sources[d.detection_id].track_id) != sources[d.detection_id]:
                raise ValueError("Association altered a measured source field")
        output.extend(rows)
    return output, {
        "association_seconds": time.perf_counter() - started,
        "external_descriptors_only": True,
        "detector_encoder_time_included": False,
    }


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    control = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
        forward = read_rows(Path(plan["inputs"][name]["forward"]["path"]))
        frames = list(range(spec["start"], spec["stop"]))
        features = {encoder: load_features(encoder, name, batches) for encoder in plan["models"]}
        predictions, audits = {}, {}
        for arm, settings in plan["association_arms"].items():
            predictions[arm], audits[arm] = run_association(
                batches, features.get(settings["encoder"]), settings, plan
            )
        clean_ids = {
            r["detection_id"]
            for r in json.loads(Path(plan["inputs"][name]["clean_lineage"]["path"]).read_text())
        }
        lookup = {
            d.detection_id: vector
            for f, batch in batches.items()
            for d, vector in zip(batch, features["sports"][f], strict=True)
            if d.detection_id in clean_ids
        }
        for arm, settings in plan["verification_arms"].items():
            result, audit = resolve_verified_lookahead(
                forward,
                frames=frames,
                frame_rate=25,
                config=LookaheadConfig(**plan["motion"]),
                clean_features=lookup,
                verification=ViewVerificationConfig(**settings),
                horizons=tuple(plan["horizons"]),
            )
            predictions["sports-" + arm], audits["sports-" + arm] = result, audit
        # Save every runtime result before loading GT for scoring.
        for arm, result in predictions.items():
            (folder / f"{arm}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in result)
            )
            write_json(folder / f"{arm}-audit.json", audits[arm])
        truth, metrics = truth_for(spec["labels"], frames), {}
        for arm, result in predictions.items():
            value = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value["guards_vs_causal"] = gates(control["clips"][name]["0"], value)
            if "events" in audits[arm]:
                views = [
                    a["view_verification"]
                    for e in audits[arm]["events"]
                    for a in e["attempts"]
                    if "view_verification" in a
                ]
                value.update(
                    view_reasons=dict(Counter(v["reason"] for v in views)),
                    accepted_encounters=sum(e["accepted"] for e in audits[arm]["events"]),
                )
            metrics[arm] = value
            print(
                name,
                arm,
                {k: value[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        for arm in ["sports-025", "sports-040"]:
            metrics[arm]["guards_vs_generic"] = gates(
                metrics[arm.replace("sports", "generic")], metrics[arm]
            )
        report["clips"][name] = metrics
    aggregate, passing = {}, []
    for arm in next(iter(report["clips"].values())):
        metrics = [c[arm] for c in report["clips"].values()]
        aggregate[arm] = {
            "macro_mean_IDF1": sum(v["IDF1"] for v in metrics) / len(metrics),
            "sum_IDSW": sum(v["IDSW"] for v in metrics),
        }
        safe = all(all(v["guards_vs_causal"].values()) for v in metrics)
        if arm in {"sports-025", "sports-040"}:
            safe = safe and all(all(v["guards_vs_generic"].values()) for v in metrics)
        meaningful = (
            aggregate[arm]["macro_mean_IDF1"] >= control["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * control["aggregate"]["0"]["sum_IDSW"]
        )
        if safe and meaningful and arm.startswith("sports-"):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing,
            key=lambda a: (aggregate[a]["macro_mean_IDF1"], a == "sports-025"),
            default=None,
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("SELECTED", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        plan = check_plan()
        acquire(plan) if stage == "acquire" else screen(plan)
