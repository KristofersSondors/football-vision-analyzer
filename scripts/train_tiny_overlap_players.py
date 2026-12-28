"""Train real late visual blocks on native tiny/partial crops, with a matched control."""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import train_sports_player_identity as previous
from run_player_reid_head_pilot import clean_crop_indices, retrieval, triplet_loss
from torch import nn
from torch.nn import functional as F

from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_visibility import clear_crop_bands
from football_vision.training.player_quality import degrade_player_crops, quality_identity_batch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/tiny-overlap-visual-training-v1"


def write_json(path, value, *, exclusive=True):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    parent = previous.checked_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/training/player_quality.py",
        ROOT / "src/football_vision/tracking/spatial_visibility.py",
        ROOT / "scripts/run_player_reid_head_pilot.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": parent["sources"],
            "weights": parent["weights"],
            "weights_sha256": parent["weights_sha256"],
            "gallery_frames": parent["gallery_frames"],
            "query_frames": parent["query_frames"],
            "parent_plan_sha256": sha256_file(previous.OUT / "locked-plan.json"),
            "source_sha256": hashes,
            "dataset": {
                "minimum_height": 20,
                "minimum_width": 6,
                "maximum_other_player_ioa": 0.5,
                "minimum_clear_horizontal_bands": 2,
                "hard_height": 40,
                "hard_overlap": 0.1,
            },
            "arms": ["native-control", "quality-aware"],
            "training": {
                "epochs": 4,
                "steps_per_epoch": 120,
                "batch_identities": 8,
                "moments_per_identity": 4,
                "seed": 102901,
                "lr_spatial": 0.00001,
                "lr_head": 0.00005,
                "weight_decay": 0.0001,
            },
            "scope": "Not another cached-head pilot: backpropagate through conv4,conv5 and signed FC on real pixel crops. Freeze earlier layers and all BN running statistics. Native control and quality arm share sources, identity/moment draws, horizontal flip draws, optimiser and final epoch. Prefer two difficult moments per identity where available. Match-local prototype CE16 + cosine triplet margin.2 + .5 original-teacher cosine anchor. Quality arm alone adds bounded reduced-detail resampling and 5-20% mean-colour rectangle erasing. Separate augmentation RNG cannot change identity sampling. Synthetic erasure is not real visibility supervision. Moderate overlapping publisher crops admitted only with >=2 geometrically clear bands; no fully hidden pseudo-positive claims.",
            "selection": "Fixed final epoch4 per arm only. Record global retrieval and size/overlap slices on existing validation, but do not mistake this for tracking. Both fixed trained arms then get the same conservative weak-edge veto/rank runtime screen on the two exposed30s blocks; compare original sports control and matched native arm. Candidate must have per-clip IDF1/HOTA nondecreasing, IDSW no increase, TP99/FP105 vs selected causal and same-mode control, plus summedIDSW<=90% causal (primary goal fewer switches). Then prospective day4000-4749/night3000-3249 and earlier short-window checks before any recommendation. No automatic default changes or relaxed gates.",
            "limits": parent["limits"]
            + " Natural crop labels are publisher supervised and alignment spot-checked, not exhaustively verified visibility. Low-resolution resampling cannot restore missing pixels. Existing old reserved/final windows remain untouched. Local GPU only; no paid service or cloud fallback.",
        },
    )


def checked_plan():
    previous.checked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(previous.OUT / "locked-plan.json") != plan["parent_plan_sha256"]:
        raise ValueError("Parent data/splits changed")
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Visual training code changed after lock")
    return plan


def source_rows(spec, frames, settings):
    truth = np.loadtxt(spec["labels"], delimiter=",")
    capture = cv2.VideoCapture(spec["video"])
    dimensions = (int(capture.get(3)), int(capture.get(4)))
    capture.release()
    result = []
    for frame in frames:
        rows = truth[truth[:, 0] == frame]
        boxes = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
        clear = clear_crop_bands(boxes, image_size=dimensions)
        intersection = np.prod(
            np.maximum(
                0,
                np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
                - np.maximum(boxes[:, None, :2], boxes[None, :, :2]),
            ),
            axis=2,
        )
        ioa = intersection / np.prod(rows[:, 4:6], axis=1)[:, None]
        np.fill_diagonal(ioa, 0)
        selected = clean_crop_indices(
            rows,
            minimum_height=settings["minimum_height"],
            maximum_ioa=settings["maximum_other_player_ioa"],
        )
        for index in selected:
            row = rows[index]
            if (
                row[4] < settings["minimum_width"]
                or clear[index].sum() < settings["minimum_clear_horizontal_bands"]
            ):
                continue
            result.append(
                {
                    "frame": frame,
                    "publisher_id": int(row[1]),
                    "bbox_xywh": row[2:6].tolist(),
                    "maximum_other_ioa": float(ioa[index].max()),
                    "clear_bands": clear[index].tolist(),
                    "difficult": bool(
                        row[5] < settings["hard_height"]
                        or ioa[index].max() >= settings["hard_overlap"]
                    ),
                }
            )
    return result


def acquire(plan):
    target = OUT / "pixels"
    target.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = previous.backend_for(plan)
    manifest = {}
    for match, spec in plan["sources"].items():
        arms = (
            [("train", spec["frames"])]
            if spec["split"] == "train"
            else [("gallery", plan["gallery_frames"]), ("query", plan["query_frames"])]
        )
        for role, frames in arms:
            if role == "train":
                lineage = source_rows(spec, frames, plan["dataset"])
            else:
                old = previous.OUT / "features" / f"{match}-{role}-lineage.json"
                lineage = json.loads(old.read_text())
            name = f"{match}-{role}"
            pixels_path = target / (name + ".npy")
            pixels = np.lib.format.open_memmap(
                pixels_path, mode="w+", dtype=np.uint8, shape=(len(lineage), 3, 256, 128)
            )
            teacher = np.empty((len(lineage), 512), np.float32)
            capture = cv2.VideoCapture(spec["video"])
            maximum = 0.0
            try:
                for number, frame in enumerate(frames):
                    indices = [i for i, row in enumerate(lineage) if row["frame"] == frame]
                    rows = [lineage[i] for i in indices]
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Native training pixel seek mismatch")
                    boxes = np.asarray(
                        [
                            [
                                r["bbox_xywh"][0],
                                r["bbox_xywh"][1],
                                r["bbox_xywh"][0] + r["bbox_xywh"][2],
                                r["bbox_xywh"][1] + r["bbox_xywh"][3],
                            ]
                            for r in rows
                        ]
                    )
                    tensor = backend.get_crops(boxes, image)
                    rgb = (
                        ((tensor * backend.std_array + backend.mean_array) * 255)
                        .round()
                        .clamp(0, 255)
                        .to(torch.uint8)
                    )
                    reconstructed = (rgb.float() / 255 - backend.mean_array) / backend.std_array
                    difference = float((reconstructed - tensor).abs().max())
                    maximum = max(maximum, difference)
                    if difference > 2e-6:
                        raise ValueError(
                            "Byte pixel cache does not preserve original crop preprocessing"
                        )
                    with torch.inference_mode():
                        features = F.normalize(
                            backend.model.fc(
                                backend.model.global_avgpool(
                                    backend.model.forward_features(reconstructed)
                                ).flatten(1)
                            ),
                            dim=1,
                        )
                    pixels[indices] = rgb.cpu().numpy()
                    teacher[indices] = features.cpu().numpy()
                    if number % 30 == 0:
                        print(
                            "Native tiny/partial pixels", name, number, "/", len(frames), flush=True
                        )
            finally:
                capture.release()
            pixels.flush()
            del pixels
            np.save(target / (name + "-teacher.npy"), teacher)
            write_json(target / (name + "-lineage.json"), lineage)
            manifest[name] = {
                "rows": len(lineage),
                "pixels_sha256": sha256_file(pixels_path),
                "teacher_sha256": sha256_file(target / (name + "-teacher.npy")),
                "lineage_sha256": sha256_file(target / (name + "-lineage.json")),
                "pixel_roundtrip_max_error": maximum,
                "tiny_rows": sum(r["bbox_xywh"][3] < 40 for r in lineage),
                "overlap_rows": sum(r.get("maximum_other_ioa", 0) >= 0.1 for r in lineage),
            }
    write_json(target / "manifest.json", manifest)


def read_pixels():
    manifest = json.loads((OUT / "pixels/manifest.json").read_text())
    data = {}
    for name, spec in manifest.items():
        folder = OUT / "pixels"
        for path, checksum in [
            (folder / (name + ".npy"), spec["pixels_sha256"]),
            (folder / (name + "-teacher.npy"), spec["teacher_sha256"]),
            (folder / (name + "-lineage.json"), spec["lineage_sha256"]),
        ]:
            if sha256_file(path) != checksum:
                raise ValueError("Native pixel training cache changed")
        data[name] = {
            "rgb": np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False),
            "teacher": np.load(folder / (name + "-teacher.npy"), allow_pickle=False),
            "lineage": json.loads((folder / (name + "-lineage.json")).read_text()),
        }
    return manifest, data


def train(plan):
    target = OUT / "training"
    target.mkdir(exist_ok=False)
    settings = plan["training"]
    torch.set_num_threads(4)
    backend = previous.backend_for(plan)
    model = backend.model.eval()
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    manifest, data = read_pixels()
    device = torch.device("cuda:0")

    def descriptor(rgb):
        values = (rgb.float() / 255 - backend.mean_array) / backend.std_array
        return F.normalize(
            model.fc(model.global_avgpool(model.forward_features(values)).flatten(1)), dim=1
        )

    def eval_pixels(role):
        cache = data["118575-" + role]
        with torch.no_grad():
            return torch.cat(
                [
                    descriptor(torch.as_tensor(np.array(cache["rgb"][i : i + 32]), device=device))
                    for i in range(0, len(cache["rgb"]), 32)
                ]
            )

    gallery_ids, query_ids = [
        torch.as_tensor(
            [r["publisher_id"] for r in data["118575-" + role]["lineage"]], device=device
        )
        for role in ["gallery", "query"]
    ]
    baseline = retrieval(eval_pixels("gallery"), gallery_ids, eval_pixels("query"), query_ids)
    if baseline["correct"] != 318 or baseline["queries"] != 660:
        raise ValueError("Native byte-cache baseline did not reproduce original sports retrieval")
    pools = {}
    for match, spec in plan["sources"].items():
        if spec["split"] != "train":
            continue
        cache = data[match + "-train"]
        keys = sorted({r["publisher_id"] for r in cache["lineage"]})
        pools[match] = {
            "cache": cache,
            "labels": np.asarray([keys.index(r["publisher_id"]) for r in cache["lineage"]]),
            "frames": np.asarray([r["frame"] for r in cache["lineage"]]),
            "difficult": np.asarray([r["difficult"] for r in cache["lineage"]]),
            "heights": np.asarray([r["bbox_xywh"][3] for r in cache["lineage"]]),
            "classes": len(keys),
        }
    reports = {}
    for arm in plan["arms"]:
        torch.manual_seed(settings["seed"])
        model.load_state_dict(base, strict=True)
        model.eval()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(("conv4.", "conv5.", "fc.")))
        prototypes = nn.ModuleDict()
        for match, pool in pools.items():
            prototype = nn.Linear(512, pool["classes"], bias=False).to(device)
            with torch.no_grad():
                prototype.weight.copy_(
                    torch.as_tensor(
                        np.stack(
                            [
                                pool["cache"]["teacher"][pool["labels"] == i].mean(0)
                                for i in range(pool["classes"])
                            ]
                        ),
                        device=device,
                    )
                )
            prototypes[match] = prototype
        spatial = [
            p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")
        ]
        neck = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": spatial, "lr": settings["lr_spatial"]},
                {"params": neck + list(prototypes.parameters()), "lr": settings["lr_head"]},
            ],
            weight_decay=settings["weight_decay"],
        )
        sampling_rng, flip_rng, augment_rng = [
            np.random.default_rng(settings["seed"] + offset) for offset in [0, 1, 2]
        ]
        started, epochs, draws = time.perf_counter(), [], []
        erasures, downscales = 0, 0
        for epoch in range(1, settings["epochs"] + 1):
            losses = []
            for step in range(settings["steps_per_epoch"]):
                match = list(pools)[step % len(pools)]
                pool = pools[match]
                indices, labels = quality_identity_batch(
                    pool["labels"],
                    pool["frames"],
                    pool["difficult"],
                    rng=sampling_rng,
                    count=settings["batch_identities"],
                    views=settings["moments_per_identity"],
                )
                flip = flip_rng.random(len(indices)) < 0.5
                draws.append({"match": match, "indices": indices.tolist(), "flips": flip.tolist()})
                rgb = (
                    torch.as_tensor(np.array(pool["cache"]["rgb"][indices]), device=device).float()
                    / 255
                )
                if arm == "quality-aware":
                    rgb, receipt = degrade_player_crops(
                        rgb, pool["heights"][indices], rng=augment_rng
                    )
                    erasures += sum(r["erased_fraction"] > 0 for r in receipt)
                    downscales += sum(r["reduced_detail"] for r in receipt)
                flip_t = torch.as_tensor(flip, device=device)
                rgb[flip_t] = rgb[flip_t].flip(3)
                values = (rgb - backend.mean_array) / backend.std_array
                features = F.normalize(
                    model.fc(model.global_avgpool(model.forward_features(values)).flatten(1)), dim=1
                )
                label_t = torch.as_tensor(labels, device=device)
                teacher = torch.as_tensor(pool["cache"]["teacher"][indices], device=device)
                logits = 16 * features @ F.normalize(prototypes[match].weight, dim=1).T
                loss = (
                    F.cross_entropy(logits, label_t)
                    + triplet_loss(features, label_t)
                    + 0.5 * (1 - (features * teacher).sum(1)).mean()
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite visual fine-tuning loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(spatial + neck, 5)
                optimizer.step()
                losses.append(float(loss.detach()))
                if step % 30 == 0:
                    write_json(
                        OUT / "status.json",
                        {
                            "status": "training",
                            "arm": arm,
                            "epoch": epoch,
                            "epochs": settings["epochs"],
                            "step": step,
                            "steps_per_epoch": settings["steps_per_epoch"],
                            "elapsed_seconds": time.perf_counter() - started,
                            "default_changed": False,
                        },
                        exclusive=False,
                    )
                    print(
                        "VISUAL TRAINING",
                        arm,
                        epoch,
                        "/",
                        settings["epochs"],
                        step,
                        "/",
                        settings["steps_per_epoch"],
                        f"loss={loss.item():.4f}",
                        flush=True,
                    )
            epochs.append({"epoch": epoch, "mean_loss": float(np.mean(losses))})
        result = retrieval(eval_pixels("gallery"), gallery_ids, eval_pixels("query"), query_ids)
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("classifier.")
        }
        changed = [k for k in state if not torch.equal(state[k], base[k])]
        if not any(k.startswith("conv4.") for k in changed) or any(
            not k.startswith(("conv4.", "conv5.", "fc."))
            or "running_" in k
            or "num_batches_tracked" in k
            for k in changed
        ):
            raise ValueError("Actual spatial training/frozen BN contract failed")
        weights = target / f"osnet_x1_0-{arm}-final4.pt"
        torch.save(
            {
                "state_dict": state,
                "model_name": "osnet_x1_0",
                "num_classes": 1,
                "preprocess": "resize",
            },
            weights,
        )
        write_json(target / (arm + "-draws.json"), draws)
        reports[arm] = {
            "retrieval": result,
            "epochs": epochs,
            "weights": str(weights),
            "weights_sha256": sha256_file(weights),
            "updated_tensors": changed,
            "draws_sha256": sha256_file(target / (arm + "-draws.json")),
            "training_seconds": time.perf_counter() - started,
            "erased_views": erasures,
            "reduced_detail_views": downscales,
        }
        print("VISUAL FINAL RETRIEVAL", arm, result["correct"], "/", result["queries"], flush=True)
    if reports["native-control"]["draws_sha256"] != reports["quality-aware"]["draws_sha256"]:
        raise ValueError("Controlled arms used different player/frame/flip draws")
    write_json(
        OUT / "comparison.json",
        {
            "baseline": baseline,
            "arms": reports,
            "dataset_counts": manifest,
            "default_changed": False,
            "final_reserve_opened": False,
            "limits": plan["limits"],
        },
    )
    write_json(
        OUT / "status.json",
        {"status": "completed", "arms": plan["arms"], "default_changed": False},
        exclusive=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "train"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        {"acquire": acquire, "train": train}[stage](checked_plan())
