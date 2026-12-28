"""Replay trained tiny/partial tracking, source descriptors and causal prefixes."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import benchmark_tiny_overlap_tracking as experiment
import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_spatial_player_tracking import input_batches
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.sportsreid import load_sports_backend


def main():
    plan = experiment.checked_plan()
    target = experiment.OUT / "verification"
    target.mkdir(exist_ok=False)
    report = json.loads((experiment.OUT / "screen/comparison.json").read_text())
    batches = {name: input_batches(plan, name) for name in plan["sources"]}
    torch.set_num_threads(4)
    neural, receipts, prefixes = [], [], []
    for model in ["native-control", "quality-aware"]:
        spec = plan["models"][model]
        backend = load_sports_backend(
            weights=Path(spec["weights"]),
            expected_sha256=spec["sha256"],
            dependency_root=experiment.ROOT / "outputs/dependencies",
        )
        for name, source in plan["sources"].items():
            features = experiment.load_features(model, name, batches[name])
            capture = cv2.VideoCapture(source["video"])
            try:
                for frame in list(batches[name])[::250][:3]:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Independent trained-encoder source seek failed")
                    batch = batches[name][frame]
                    boxes = np.asarray(
                        [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                    )
                    reproduced = backend.get_features(boxes, image)
                    for index, d in enumerate(batch[:4]):
                        difference = float(
                            np.max(np.abs(features[frame][index] - reproduced[index]))
                        )
                        if not np.allclose(
                            features[frame][index], reproduced[index], atol=1e-5, rtol=1e-5
                        ):
                            raise ValueError("Actual native runtime descriptor did not reproduce")
                        neural.append(
                            {
                                "model": model,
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
        frames = list(batches[name])
        features = {
            model: experiment.load_features(model, name, batches[name]) for model in plan["models"]
        }
        measured = {d.detection_id: d for batch in batches[name].values() for d in batch}
        truth = truth_for(spec["labels"], frames)
        for arm, settings in plan["arms"].items():
            vectors = features[settings["model"]]
            result, audit = experiment.run_arm(name, spec, batches[name], vectors, settings)
            expected_rows = read_rows(experiment.OUT / "screen" / name / (arm + ".jsonl"))
            if result != expected_rows:
                raise ValueError("Trained tiny/partial runtime output differs")
            if any(
                replace(d, track_id=measured[d.detection_id].track_id) != measured[d.detection_id]
                for d in result
            ):
                raise ValueError("A measured source field changed")
            metrics = evaluate_identities(
                result,
                truth,
                frames,
                trackeval_root=experiment.ROOT / "outputs/dependencies/TrackEval",
            )
            expected = report["clips"][name][arm]
            if any(
                not np.isclose(metrics[k], expected[k], atol=1e-12, rtol=0) for k in METRICS
            ) or any(audit[k] != expected[k] for k in audit):
                raise ValueError("Official identity metrics or evidence counts differ")
            for length in [200, 500]:
                selected = frames[:length]
                prefix, _ = experiment.run_arm(
                    name, spec, {f: batches[name][f] for f in selected}, vectors, settings
                )
                if prefix != [d for d in result if d.frame_index <= selected[-1]]:
                    raise ValueError("A future frame changed causal tracking output")
                prefixes.append({"source": name, "arm": arm, "length": length, "exact": True})
            receipts.append(
                {
                    "source": name,
                    "arm": arm,
                    "exact_predictions": True,
                    "official_metrics_reproduced": True,
                    "measured_fields_preserved": True,
                }
            )
        print("Verified actual tiny/partial runtime:", name, flush=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "native_trained_descriptor_checks": neural,
                "results": receipts,
                "prefixes": prefixes,
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Twelve cached source/arm full output/official-metric replays,24 causal prefixes and48 original-video trained-crop descriptor checks. No claim of independent unseen-match testing or a second full detector run.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
