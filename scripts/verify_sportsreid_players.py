"""Reproduce football-model association, measurements, source crops and tensor lineage."""

import gc
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import load_batches
from benchmark_sportsreid_players import (
    OUT,
    PROVENANCE,
    ROOT,
    check_plan,
    encoder_for,
    load_features,
    run_association,
)
from prepare_sportsreid_osnet import MODEL, safe_checkpoint
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    resolve_verified_lookahead,
)


def main():
    plan = check_plan()
    target = OUT / "verification"
    target.mkdir(exist_ok=False)
    report = json.loads((OUT / "screen/comparison.json").read_text())
    download = json.loads((PROVENANCE / "download-manifest.json").read_text())
    if sha256_file(MODEL) != download["model_sha256"]:
        raise ValueError("Original author checkpoint changed")
    original = safe_checkpoint(MODEL)
    state = {
        k.removeprefix("module."): v
        for k, v in original["state_dict"].items()
        if not k.removeprefix("module.").startswith("classifier.")
    }
    exported = torch.load(
        Path(plan["models"]["sports"]["weights"]), map_location="cpu", weights_only=True
    )["state_dict"]
    if set(exported) != set(state) or any(not torch.equal(exported[k], state[k]) for k in state):
        raise ValueError("Export altered an original inference tensor")
    tensor_count = len(state)
    del original, state
    gc.collect()
    torch.set_num_threads(4)
    neural_checks, receipts, row_count = [], [], 0
    all_batches = {
        name: load_batches(Path(plan["inputs"][name]["batches"]["path"]))
        for name in plan["sources"]
    }
    for encoder in plan["models"]:
        backend = encoder_for(plan, encoder)
        if encoder == "sports":
            runtime = backend.model.state_dict()
            if any(not torch.equal(runtime[k].cpu(), exported[k]) for k in exported):
                raise ValueError("Runtime model differs from tensor-only export")
        for name, spec in plan["sources"].items():
            batches = all_batches[name]
            features = load_features(encoder, name, batches)
            if sorted(features) != list(range(spec["start"], spec["stop"])):
                raise ValueError("Feature frames are not the exact continuous source interval")
            if any(
                features[f].shape != (len(batch), 512) or not np.isfinite(features[f]).all()
                for f, batch in batches.items()
            ):
                raise ValueError("Descriptor dimensions/content changed")
            row_count += sum(len(v) for v in features.values())
            capture = cv2.VideoCapture(spec["video"])
            try:
                for frame in list(batches)[::250][:3]:
                    batch = batches[frame]
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Independent neural source seek failed")
                    boxes = np.asarray(
                        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                    )
                    reproduced = backend.get_features(boxes, image)
                    for index, d in enumerate(batch[:4]):
                        difference = float(
                            np.max(np.abs(reproduced[index] - features[frame][index]))
                        )
                        if not np.allclose(
                            reproduced[index], features[frame][index], atol=1e-5, rtol=1e-5
                        ):
                            raise ValueError(
                                f"Independent descriptor mismatch {encoder} {name} {frame}: {difference}"
                            )
                        neural_checks.append(
                            {
                                "encoder": encoder,
                                "source": name,
                                "frame": frame,
                                "detection_id": d.detection_id,
                                "max_difference": difference,
                            }
                        )
            finally:
                capture.release()
        del backend
    for name, spec in plan["sources"].items():
        batches = all_batches[name]
        frames = list(range(spec["start"], spec["stop"]))
        features = {e: load_features(e, name, batches) for e in plan["models"]}
        sources = {d.detection_id: d for b in batches.values() for d in b}
        forward = read_rows(Path(plan["inputs"][name]["forward"]["path"]))
        truth = truth_for(spec["labels"], frames)
        results, audits = {}, {}
        for arm, settings in plan["association_arms"].items():
            results[arm], audits[arm] = run_association(
                batches, features.get(settings["encoder"]), settings, plan
            )
        clean_ids = {
            r["detection_id"]
            for r in json.loads(Path(plan["inputs"][name]["clean_lineage"]["path"]).read_text())
        }
        clean = {
            d.detection_id: v
            for f, batch in batches.items()
            for d, v in zip(batch, features["sports"][f], strict=True)
            if d.detection_id in clean_ids
        }
        for arm, settings in plan["verification_arms"].items():
            key = "sports-" + arm
            results[key], audits[key] = resolve_verified_lookahead(
                forward,
                frames=frames,
                frame_rate=25,
                config=LookaheadConfig(**plan["motion"]),
                clean_features=clean,
                verification=ViewVerificationConfig(**settings),
                horizons=tuple(plan["horizons"]),
            )
        for arm, rows in results.items():
            if rows != read_rows(OUT / "screen" / name / f"{arm}.jsonl"):
                raise ValueError("Frozen tracking predictions did not reproduce")
            if any(
                replace(d, track_id=sources[d.detection_id].track_id) != sources[d.detection_id]
                for d in rows
            ):
                raise ValueError("A measurement/score/flag was invented or changed")
            metrics = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            expected = report["clips"][name][arm]
            if any(not np.isclose(metrics[k], expected[k], atol=1e-12, rtol=0) for k in METRICS):
                raise ValueError("Official metrics did not reproduce")
            receipts.append(
                {
                    "source": name,
                    "arm": arm,
                    "exact_predictions": True,
                    "official_metrics_reproduced": True,
                    "measured_fields_unchanged": True,
                }
            )
        print("Verified all seven arms:", name, flush=True)
    files = [
        Path(__file__),
        ROOT / "tests/unit/test_sportsreid_research.py",
        ROOT / "tests/integration/test_sportsreid_source_alignment.py",
    ]
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        destination = target / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "original_to_export_and_runtime_inference_tensors": tensor_count,
                "aligned_descriptor_rows": row_count,
                "independently_reencoded_crops": neural_checks,
                "results": receipts,
                "source_sha256": hashes,
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Full cached tracking/metric replay plus 48 independently encoded native-video crops. "
                "Exposed development footage, not an unseen-game or full second neural inference test.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
