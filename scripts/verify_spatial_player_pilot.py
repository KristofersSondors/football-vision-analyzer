"""Reconstruct native spatial pools and reproduce training plus masked retrieval."""

import json
import shutil
from pathlib import Path

import cv2
import diagnose_spatial_player_visibility as visibility
import numpy as np
import pilot_spatial_player_reid as pilot
import torch
from run_player_reid_head_pilot import clean_crop_indices

from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_reid import SpatialDescriptorHead, spatial_pools


def main():
    plan = pilot.checked_plan()
    original, original_visibility = pilot.OUT, visibility.OUT
    target = original / "verification"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = pilot.previous.backend_for(plan)
    manifest, caches = pilot.read_caches()
    checks = []
    for name, item in manifest.items():
        match, role = name.split("-")
        spec = plan["sources"][match]
        cached = caches[name]
        lineage = json.loads(Path(item["lineage"]).read_text())
        truth = np.loadtxt(spec["labels"], delimiter=",")
        frames = sorted(set(cached["frames"].tolist()))
        capture = cv2.VideoCapture(spec["video"])
        try:
            for frame in [frames[0], frames[len(frames) // 2], frames[-1]]:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Independent spatial source seek failed")
                rows = truth[truth[:, 0] == frame]
                if role == "train":
                    rows = rows[clean_crop_indices(rows)]
                boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
                tensor = backend.get_crops(boxes, image)
                if role == "train":
                    tensor = torch.cat([tensor, tensor.flip(3)])
                with torch.inference_mode():
                    g, p = spatial_pools(backend.model.forward_features(tensor))
                g, p = g.cpu().numpy(), p.cpu().numpy()
                indices = np.flatnonzero(cached["frames"] == frame)
                if len(indices) != len(g):
                    raise ValueError("Spatial source row count differs")
                for local in [0, 1, len(g) - 2, len(g) - 1]:
                    index = int(indices[local])
                    row = rows[local % len(rows)]
                    if (
                        not np.array_equal(row[2:6], lineage[index]["bbox_xywh"])
                        or int(row[1]) != cached["identities"][index]
                    ):
                        raise ValueError("Spatial source coordinates or identity changed")
                    errors = {}
                    for key, reproduced in [("global_values", g), ("regions", p)]:
                        error = float(np.max(np.abs(cached[key][index] - reproduced[local])))
                        if not np.allclose(
                            cached[key][index], reproduced[local], atol=1e-5, rtol=1e-5
                        ):
                            raise ValueError("Independent native spatial pool did not reproduce")
                        errors[key] = error
                    checks.append(
                        {
                            "pool": name,
                            "frame": frame,
                            "row": index,
                            "mirrored": lineage[index]["mirrored"],
                            "max_difference": errors,
                        }
                    )
        finally:
            capture.release()
    replay = target / "training-replay"
    replay.mkdir()
    shutil.copytree(original / "features", replay / "features")
    pilot.OUT = replay
    pilot.fit(plan)
    pilot.OUT = original
    expected = json.loads((original / "comparison.json").read_text())
    actual = json.loads((replay / "comparison.json").read_text())
    for key in [
        "retrieval",
        "epochs",
        "selected_for_runtime",
        "updated_tensors",
        "training_original_crops",
    ]:
        if expected[key] != actual[key]:
            raise ValueError(f"Regional training replay differs: {key}")
    state_a = torch.load(expected["weights"], map_location="cpu", weights_only=True)["state_dict"]
    state_b = torch.load(actual["weights"], map_location="cpu", weights_only=True)["state_dict"]
    if set(state_a) != set(state_b) or any(
        not torch.equal(state_a[k], state_b[k]) for k in state_a
    ):
        raise ValueError("Regional final tensors did not reproduce")
    untrained = SpatialDescriptorHead(backend.model.fc).cpu().eval().state_dict()
    unchanged = [k for k in state_a if k not in expected["updated_tensors"]]
    if any(not torch.equal(state_a[k], untrained[k]) for k in unchanged):
        raise ValueError("Frozen global head or BN statistic changed")
    masked = target / "masked-retrieval-replay"
    masked.mkdir()
    shutil.copy2(original_visibility / "locked-plan.json", masked / "locked-plan.json")
    visibility.OUT = masked
    visibility.main()
    visibility.OUT = original_visibility
    expected_mask = json.loads((original_visibility / "comparison.json").read_text())
    actual_mask = json.loads((masked / "comparison.json").read_text())
    if expected_mask != actual_mask:
        raise ValueError("Masked retrieval predictions or metrics did not reproduce exactly")
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "independent_source_crops": checks,
                "exact_training_and_retrieval_replay": True,
                "exact_masked_retrieval_replay": True,
                "regional_inference_tensors_reproduced": len(state_a),
                "frozen_global_and_BN_tensors_unchanged": len(unchanged),
                "training_result_sha256": sha256_file(original / "comparison.json"),
                "masked_result_sha256": sha256_file(original_visibility / "comparison.json"),
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "60 native-source crop reconstructions and exact cached regional-training/retrieval replay. Not a complete second backbone extraction or an independent unseen-game result.",
            },
            indent=2,
        )
    )
    print(
        "Verified native regional pools, all trained tensors, fixed epochs and masked retrieval",
        flush=True,
    )


if __name__ == "__main__":
    main()
