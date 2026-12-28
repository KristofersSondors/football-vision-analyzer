"""Verify native pixel lineage and replay the matched late-visual training arms."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import train_tiny_overlap_players as training
from torch.nn import functional as F

from football_vision.pipeline import sha256_file


def main():
    plan = training.checked_plan()
    original = training.OUT
    target = original / "verification"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = training.previous.backend_for(plan)
    _, data = training.read_pixels()
    checks = []
    for name, cache in data.items():
        match, _ = name.split("-")
        spec = plan["sources"][match]
        rows = cache["lineage"]
        truth = np.loadtxt(spec["labels"], delimiter=",")
        capture = cv2.VideoCapture(spec["video"])
        frames = sorted({r["frame"] for r in rows})
        try:
            for frame in [frames[0], frames[len(frames) // 2], frames[-1]]:
                indices = [i for i, row in enumerate(rows) if row["frame"] == frame]
                records = [rows[i] for i in indices]
                source = truth[truth[:, 0] == frame]
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Independent training frame seek failed")
                boxes = np.asarray(
                    [
                        [
                            r["bbox_xywh"][0],
                            r["bbox_xywh"][1],
                            r["bbox_xywh"][0] + r["bbox_xywh"][2],
                            r["bbox_xywh"][1] + r["bbox_xywh"][3],
                        ]
                        for r in records
                    ]
                )
                tensor = backend.get_crops(boxes, image)
                rgb = (
                    ((tensor * backend.std_array + backend.mean_array) * 255)
                    .round()
                    .clamp(0, 255)
                    .byte()
                    .cpu()
                    .numpy()
                )
                with torch.inference_mode():
                    teacher = (
                        F.normalize(
                            backend.model.fc(
                                backend.model.global_avgpool(
                                    backend.model.forward_features(tensor)
                                ).flatten(1)
                            ),
                            dim=1,
                        )
                        .cpu()
                        .numpy()
                    )
                for local in [0, 1, len(records) - 2, len(records) - 1]:
                    index = indices[local]
                    record = records[local]
                    official = source[source[:, 1] == record["publisher_id"]]
                    if len(official) != 1 or not np.array_equal(
                        official[0, 2:6], record["bbox_xywh"]
                    ):
                        raise ValueError(
                            "Training crop differs from publisher source ID/coordinates"
                        )
                    if not np.array_equal(rgb[local], cache["rgb"][index]):
                        raise ValueError("Native RGB pixels did not reconstruct exactly")
                    difference = float(np.max(np.abs(teacher[local] - cache["teacher"][index])))
                    if not np.allclose(
                        teacher[local], cache["teacher"][index], atol=1e-5, rtol=1e-5
                    ):
                        raise ValueError("Teacher descriptor did not reproduce")
                    checks.append(
                        {
                            "pool": name,
                            "frame": frame,
                            "row": index,
                            "exact_rgb": True,
                            "teacher_max_difference": difference,
                        }
                    )
        finally:
            capture.release()
    teacher_state = {k: v.detach().cpu().clone() for k, v in backend.model.state_dict().items()}
    del backend, data
    # Hard links preserve exact immutable pixel-cache bytes without duplicating
    # ~500MB. The training/replay code only opens these files read-only.
    replay = target / "training-replay"
    (replay / "pixels").mkdir(parents=True)
    for source in (original / "pixels").iterdir():
        (replay / "pixels" / source.name).hardlink_to(source)
    training.OUT = replay
    training.train(plan)
    training.OUT = original
    expected = json.loads((original / "comparison.json").read_text())
    actual = json.loads((replay / "comparison.json").read_text())
    if expected["baseline"] != actual["baseline"]:
        raise ValueError("Original sports retrieval baseline differs")
    receipts = []
    for arm in plan["arms"]:
        before, after = expected["arms"][arm], actual["arms"][arm]
        for key in [
            "retrieval",
            "epochs",
            "draws_sha256",
            "updated_tensors",
            "erased_views",
            "reduced_detail_views",
        ]:
            if before[key] != after[key]:
                raise ValueError(f"Visual training replay differs: {arm} {key}")
        first = torch.load(before["weights"], map_location="cpu", weights_only=True)["state_dict"]
        second = torch.load(after["weights"], map_location="cpu", weights_only=True)["state_dict"]
        if set(first) != set(second) or any(not torch.equal(first[k], second[k]) for k in first):
            raise ValueError("Late visual training model tensors did not reproduce exactly")
        unchanged = [k for k in first if k not in before["updated_tensors"]]
        if any(not torch.equal(first[k], teacher_state[k]) for k in unchanged):
            raise ValueError("A frozen earlier layer or BN statistic changed")
        receipts.append(
            {
                "arm": arm,
                "exact_loss_and_retrieval_replay": True,
                "inference_tensors_reproduced": len(first),
                "spatial_and_neck_updated_tensors": len(before["updated_tensors"]),
                "frozen_tensors_unchanged": len(unchanged),
            }
        )
    if (
        expected["arms"]["native-control"]["draws_sha256"]
        != expected["arms"]["quality-aware"]["draws_sha256"]
    ):
        raise ValueError("Model arms did not use the same identity/moment/flip draws")
    # Ensure neither the original nor the read-only replay changed cached input bytes.
    training.read_pixels()
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "native_source_checks": checks,
                "arms": receipts,
                "same_identity_frame_and_flip_draws": True,
                "original_result_sha256": sha256_file(original / "comparison.json"),
                "script_sha256": sha256_file(Path(__file__)),
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "60 native crop checks and exact replay of the same fixed training arms. No independent unseen-match accuracy is claimed. Read-only hard-linked pixel caches avoid duplicating the native input dataset.",
            },
            indent=2,
        )
    )
    print(
        "Verified native RGB, teacher descriptors, both real visual-training arms and all tensors",
        flush=True,
    )


if __name__ == "__main__":
    main()
