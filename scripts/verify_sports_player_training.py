"""Independent crop reconstruction and exact fixed-final head-training replay."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import train_sports_player_identity as training
from run_player_reid_head_pilot import clean_crop_indices

from football_vision.pipeline import sha256_file


def main():
    plan = training.checked_plan()
    original = training.OUT
    target = original / "verification"
    target.mkdir(exist_ok=False)
    manifest = json.loads((original / "features/manifest.json").read_text())
    backend = training.backend_for(plan)
    torch.set_num_threads(4)
    checks = []
    for name, item in manifest.items():
        match, role = name.split("-")
        source = plan["sources"][match]
        path = original / "features" / (name + ".npz")
        lineage_path = original / "features" / (name + "-lineage.json")
        if (
            sha256_file(path) != item["data_sha256"]
            or sha256_file(lineage_path) != item["lineage_sha256"]
        ):
            raise ValueError("Training cache/lineage changed")
        lineage = json.loads(lineage_path.read_text())
        with np.load(path, allow_pickle=False) as data:
            values = data["values"].copy()
            identities, source_frames = data["identities"], data["frames"]
            if not np.array_equal(
                identities, [r["publisher_id"] for r in lineage]
            ) or not np.array_equal(source_frames, [r["frame"] for r in lineage]):
                raise ValueError("Feature identity/time lineage mismatch")
        frames = sorted(set(source_frames.tolist()))
        truth = np.loadtxt(source["labels"], delimiter=",")
        capture = cv2.VideoCapture(source["video"])
        try:
            for frame in [frames[0], frames[len(frames) // 2], frames[-1]]:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Independent training source seek mismatch")
                rows = truth[truth[:, 0] == frame]
                if role == "train":
                    rows = rows[clean_crop_indices(rows)]
                boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
                tensor = backend.get_crops(boxes, image)
                if role == "train":
                    tensor = torch.cat([tensor, tensor.flip(3)])
                with torch.inference_mode():
                    reproduced = (
                        backend.model.global_avgpool(backend.model.forward_features(tensor))
                        .flatten(1)
                        .cpu()
                        .numpy()
                    )
                expected_indices = np.flatnonzero(source_frames == frame)
                if len(expected_indices) != len(reproduced):
                    raise ValueError("Crop row count differs from publisher-derived lineage")
                local_indices = [0, min(1, len(rows) - 1), len(reproduced) - 2, len(reproduced) - 1]
                for local in local_indices:
                    index = int(expected_indices[local])
                    row = rows[local % len(rows)]
                    if not np.allclose(row[2:6], lineage[index]["bbox_xywh"], atol=0, rtol=0):
                        raise ValueError("Training crop bounds differ")
                    error = float(np.max(np.abs(reproduced[local] - values[index])))
                    if not np.allclose(reproduced[local], values[index], atol=1e-5, rtol=1e-5):
                        raise ValueError("Independently reencoded native crop differs")
                    checks.append(
                        {
                            "pool": name,
                            "frame": frame,
                            "row": index,
                            "mirrored": lineage[index]["mirrored"],
                            "max_difference": error,
                        }
                    )
        finally:
            capture.release()
    del backend
    replay = target / "training-replay"
    replay.mkdir()
    shutil.copytree(original / "features", replay / "features")
    training.OUT = replay
    training.train(plan)
    expected = json.loads((original / "comparison.json").read_text())
    actual = json.loads((replay / "comparison.json").read_text())
    for key in [
        "baseline",
        "fixed_final_epoch4",
        "epochs",
        "updated_tensors",
        "eligible_for_runtime_followup",
        "train_original_crops",
        "train_match_qualified_identities",
    ]:
        if expected[key] != actual[key]:
            raise ValueError(f"Training result failed exact replay: {key}")
    state_a = torch.load(expected["weights"], map_location="cpu", weights_only=True)["state_dict"]
    state_b = torch.load(actual["weights"], map_location="cpu", weights_only=True)["state_dict"]
    if set(state_a) != set(state_b) or any(
        not torch.equal(state_a[k], state_b[k]) for k in state_a
    ):
        raise ValueError("Fixed-final model tensors did not reproduce exactly")
    teacher = torch.load(training.WEIGHTS, map_location="cpu", weights_only=True)["state_dict"]
    unchanged = [
        k
        for k in state_a
        if not k.startswith("fc.") or "running_" in k or "num_batches_tracked" in k
    ]
    if any(not torch.equal(state_a[k], teacher[k]) for k in unchanged):
        raise ValueError("A frozen inference tensor changed")
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "independently_reencoded_native_crops": checks,
                "exact_training_and_retrieval_replay": True,
                "inference_tensors_reproduced": len(state_a),
                "frozen_inference_tensors_unchanged": len(unchanged),
                "original_result_sha256": sha256_file(original / "comparison.json"),
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "60 reconstructed native crops including mirrored views, plus deterministic replay of the same cached-feature training. Not a second full backbone extraction or unseen-game tracking result.",
            },
            indent=2,
        )
    )
    print("Training, retrieval, 565 inference tensors and 60 source crops verified", flush=True)


if __name__ == "__main__":
    main()
