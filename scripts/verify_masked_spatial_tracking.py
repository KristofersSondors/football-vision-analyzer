"""Reproduce masked runtime measurements, official metrics, source crops and prefixes."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import benchmark_masked_spatial_tracking as experiment
import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_reid import spatial_pools


def main():
    parent, plan = experiment.checked_plan()
    target = experiment.OUT / "verification"
    target.mkdir(exist_ok=False)
    report = json.loads((experiment.OUT / "screen/comparison.json").read_text())
    experiment.features.OUT = experiment.OUT
    torch.set_num_threads(4)
    backend = experiment.pilot.previous.backend_for(parent)
    head = experiment.features.regional_head(backend, plan)
    neural, results, prefixes = [], [], []
    for name, spec in plan["sources"].items():
        batches = experiment.features.input_batches(plan, name)
        encoded = experiment.features.features_for(name, batches)
        capture = cv2.VideoCapture(spec["video"])
        try:
            for frame in list(batches)[::250][:3]:
                batch = batches[frame]
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Independent runtime source seek failed")
                boxes = np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], np.float32
                )
                with torch.inference_mode():
                    g, parts = spatial_pools(
                        backend.model.forward_features(backend.get_crops(boxes, image))
                    )
                    reproduced = head(g, parts).cpu().numpy()
                for index, d in enumerate(batch[:4]):
                    difference = float(np.max(np.abs(reproduced[index] - encoded[frame][index])))
                    if not np.allclose(
                        reproduced[index], encoded[frame][index], atol=1e-5, rtol=1e-5
                    ):
                        raise ValueError("Native runtime regional descriptor differs")
                    neural.append(
                        {
                            "source": name,
                            "frame": frame,
                            "detection_id": d.detection_id,
                            "max_difference": difference,
                        }
                    )
        finally:
            capture.release()
        measured = {d.detection_id: d for batch in batches.values() for d in batch}
        frames = list(batches)
        truth = truth_for(spec["labels"], frames)
        for arm, settings in plan["arms"].items():
            rows, audit = experiment.run_arm(name, spec, batches, encoded, settings)
            cached = read_rows(experiment.OUT / "screen" / name / (arm + ".jsonl"))
            if rows != cached:
                raise ValueError("Masked runtime outputs did not reproduce exactly")
            if any(
                replace(d, track_id=measured[d.detection_id].track_id) != measured[d.detection_id]
                for d in rows
            ):
                raise ValueError("A measured source field changed")
            actual = evaluate_identities(
                rows,
                truth,
                frames,
                trackeval_root=experiment.ROOT / "outputs/dependencies/TrackEval",
            )
            expected = report["clips"][name][arm]
            if any(
                not np.isclose(actual[k], expected[k], atol=1e-12, rtol=0) for k in METRICS
            ) or any(audit[k] != expected[k] for k in audit):
                raise ValueError("Official metrics or runtime evidence counts differ")
            for length in [200, 500]:
                selected_frames = frames[:length]
                subset = {f: batches[f] for f in selected_frames}
                prefix, _ = experiment.run_arm(name, spec, subset, encoded, settings)
                if prefix != [d for d in rows if d.frame_index <= selected_frames[-1]]:
                    raise ValueError("Future frames altered causal prefix")
                prefixes.append({"source": name, "arm": arm, "length": length, "exact": True})
            results.append(
                {
                    "source": name,
                    "arm": arm,
                    "exact_outputs": True,
                    "official_metrics_reproduced": True,
                    "source_measurements_preserved": True,
                }
            )
        print("Verified masked runtime source:", name, flush=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "native_runtime_crop_reencodings": neural,
                "results": results,
                "prefix_checks": prefixes,
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Eight full cached source/arm output and official-metric replays, 16 causal prefixes and 24 native predicted-crop encodings. Exposed development blocks, not an unseen-game result or second full detector inference run.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
