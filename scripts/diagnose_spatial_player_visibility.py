"""Prospective follow-up: mask overlap-contaminated horizontal crop regions."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pilot_spatial_player_reid as pilot
import torch

from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_reid import SpatialDescriptorHead
from football_vision.tracking.spatial_visibility import (
    clear_crop_bands,
    masked_similarity,
    region_prototypes,
)

ROOT = pilot.ROOT
OUT = pilot.OUT / "visibility-followup"


def prepare():
    plan = pilot.checked_plan()
    OUT.mkdir(exist_ok=False)
    result = json.loads((pilot.OUT / "comparison.json").read_text())
    if result["selected_for_runtime"] is not None:
        raise ValueError("Do not replace a passing prior candidate with an unplanned follow-up")
    hashes = {}
    for path in [Path(__file__), ROOT / "src/football_vision/tracking/spatial_visibility.py"]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    with (OUT / "locked-plan.json").open("x") as stream:
        json.dump(
            {
                "parent_result_sha256": sha256_file(pilot.OUT / "comparison.json"),
                "source_sha256": hashes,
                "arms": ["signed-masked", "trained-masked"],
                "maximum_overlap": 0.25,
                "minimum_gallery_moments_per_band": 3,
                "hypothesis": "After uniform regional training missed the original gate, test whether overlap-contaminated crop bands explain lost discriminability. Ignore bands with >25% union-overlap/native-picture truncation. No front/back order inferred, no pixel visibility truth claimed. Gallery band prototypes need three distinct moments. Use only mutually usable bands, half global/half mean local cosine; when none, global cosine only. No additional neural training or feature acquisition.",
                "selection": "Both arms fixed before scoring. Require macro rank1 >= original global+.02 and overall rank1 nondecreasing, same as parent; no threshold relaxation for 331/660 near-miss. Highest macro, tie untrained. Any pass permits only a separately locked masked-distance runtime experiment, never use these masks as GT visibility supervision or deployable tracking accuracy.",
                "limits": plan["limits"]
                + " Box-overlap hints can over-exclude rear players or miss unlabelled occluders. Retrieval masks use the same publisher crop boxes as the existing diagnostic, not deployable predicted masks.",
            },
            stream,
            indent=2,
        )


def main():
    plan = pilot.checked_plan()
    locked = json.loads((OUT / "locked-plan.json").read_text())
    for path, expected in locked["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Visibility code changed after lock")
    if sha256_file(pilot.OUT / "comparison.json") != locked["parent_result_sha256"]:
        raise ValueError("Regional parent result changed")
    torch.set_num_threads(4)
    backend = pilot.previous.backend_for(plan)
    _, caches = pilot.read_caches()
    masks = {}
    source = plan["sources"]["118575"]
    capture = cv2.VideoCapture(source["video"])
    size = (int(capture.get(3)), int(capture.get(4)))
    capture.release()
    data = np.loadtxt(source["labels"], delimiter=",")
    for role in ["gallery", "query"]:
        cached = caches["118575-" + role]
        mask = np.empty((len(cached["identities"]), 4), bool)
        for frame in sorted(set(cached["frames"].tolist())):
            rows = data[data[:, 0] == frame]
            indices = np.flatnonzero(cached["frames"] == frame)
            if not np.array_equal(cached["identities"][indices], rows[:, 1]):
                raise ValueError("Visibility labels no longer align to cached player crops")
            boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
            mask[indices] = clear_crop_bands(
                boxes, image_size=size, maximum_overlap=locked["maximum_overlap"]
            )
        masks[role] = mask
    result, candidate = {}, []
    baseline = json.loads((pilot.OUT / "comparison.json").read_text())["retrieval"]["global"]
    for arm in locked["arms"]:
        head = SpatialDescriptorHead(backend.model.fc).cuda().eval()
        if arm == "trained-masked":
            comparison = json.loads((pilot.OUT / "comparison.json").read_text())
            if sha256_file(Path(comparison["weights"])) != comparison["weights_sha256"]:
                raise ValueError("Regional checkpoint changed")
            head.load_state_dict(
                torch.load(comparison["weights"], map_location="cuda:0", weights_only=True)[
                    "state_dict"
                ],
                strict=True,
            )
        encoded = {}
        for role in ["gallery", "query"]:
            cache = caches["118575-" + role]
            parts = []
            with torch.inference_mode():
                for i in range(0, len(cache["identities"]), 128):
                    parts.append(
                        head(
                            torch.as_tensor(cache["global_values"][i : i + 128], device="cuda"),
                            torch.as_tensor(cache["regions"][i : i + 128], device="cuda"),
                        )
                        .cpu()
                        .numpy()
                    )
            value = np.concatenate(parts)
            encoded[role] = (
                value[:, :512] / np.sqrt(0.5),
                value[:, 512:].reshape(-1, 4, 512) / np.sqrt(0.125),
            )
        gallery = caches["118575-gallery"]
        keys, global_ref, part_ref, clear_ref = region_prototypes(
            *encoded["gallery"],
            masks["gallery"],
            gallery["identities"],
            gallery["frames"],
            minimum_moments=locked["minimum_gallery_moments_per_band"],
        )
        similarity = masked_similarity(
            *encoded["query"], masks["query"], global_ref, part_ref, clear_ref
        )
        prediction = keys[similarity.argmax(1)]
        labels = caches["118575-query"]["identities"]
        correct = prediction == labels
        metrics = {
            "correct": int(correct.sum()),
            "queries": len(labels),
            "rank1": float(correct.mean()),
            "macro_rank1": float(
                np.mean([correct[labels == identity].mean() for identity in keys])
            ),
            "predictions": prediction.tolist(),
        }
        result[arm] = metrics
        if (
            metrics["macro_rank1"] >= baseline["macro_rank1"] + 0.02
            and metrics["rank1"] >= baseline["rank1"]
        ):
            candidate.append(arm)
        print(
            "VISIBILITY RETRIEVAL",
            arm,
            metrics["correct"],
            "/",
            len(labels),
            metrics["macro_rank1"],
            flush=True,
        )
    with (OUT / "comparison.json").open("x") as stream:
        json.dump(
            {
                "retrieval": result,
                "global_control": baseline,
                "usable_bands": {
                    k: {
                        "clear": int(v.sum()),
                        "total": v.size,
                        "crops_with_excluded_bands": int((~v).any(axis=1).sum()),
                    }
                    for k, v in masks.items()
                },
                "selected_for_runtime_protocol": max(
                    candidate,
                    key=lambda a: (result[a]["macro_rank1"], a == "signed-masked"),
                    default=None,
                ),
                "runtime_changed": False,
                "final_reserve_opened": False,
                "limits": locked["limits"],
            },
            stream,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    prepare() if parser.parse_args().stage == "prepare" else main()
