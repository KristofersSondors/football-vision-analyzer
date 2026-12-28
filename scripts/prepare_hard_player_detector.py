"""Mine only admitted training contexts and build balanced tiny/overlap/replay pools."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from expanded_player_detector import OUT as BASE
from expanded_player_detector import ROOT, write
from expanded_player_detector import plan as parent_plan

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file
from football_vision.training.expanded_players import project_player_boxes
from football_vision.training.hard_player_sampling import difficult_context_cases, focused_bounds

OUT = BASE.parent / "focused-player-detector-v1"


def prepare():
    parent = parent_plan()
    initial = json.loads((BASE / "candidate.json").read_text())
    if sha256_file(Path(initial["checkpoint"])) != initial["sha256"]:
        raise ValueError("Starting trained detector changed")
    for source in parent["sources"].values():
        if source["split"] == "train":
            for kind in ["video", "labels"]:
                if sha256_file(Path(source[kind])) != source[kind + "_sha256"]:
                    raise ValueError("Admitted training source changed")
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/training/hard_player_sampling.py",
        ROOT / "src/football_vision/training/expanded_players.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "seed": 20261031,
            "initial": initial,
            "sources": parent["sources"],
            "source_sha256": hashes,
            "parent_annotations_sha256": {
                split: sha256_file(BASE / "dataset" / split / "_annotations.coco.json")
                for split in ["train", "valid"]
            },
            "budget": {"tiny": 400, "overlap": 400, "negative": 200},
            "quota": {"replay": 720, "tiny": 450, "overlap": 450, "negative": 180},
            "training": {
                "epochs": 6,
                "batch_size": 1,
                "grad_accum_steps": 4,
                "resolution": 896,
                "lr": 2e-5,
                "lr_encoder": 2e-6,
                "lr_drop": 4,
                "warmup_epochs": 0.25,
                "use_ema": False,
            },
            "validation_selection": "Keep exact150 crop validation images/labels. Export every epoch. On these crops only, evaluate thresholds.35,.45,.55,.65. Select max TP among epoch/threshold pairs with precision >= initial .35 precision minus .005 absolute and TP>=initial .35 TP; ties precision then earliest epoch then higher threshold. If none passes choose fixed epoch6/.35 and flag failure. No epoch/threshold selection on either full video. Broad crop AP also logged.",
            "evaluation": "After checkpoint+threshold selection, freeze its hash and test all3000 frames of each118575/132831 at896 with same2x3 tiles. Compare same-field single-detector ByteTrack and unchanged latest confirmed-birth offline pipeline. Old pipeline must reproduce370/240 switches and49613/63032 matches before new-model testing. No tracker retuning. Runtime old COCO corroborating detector stays unchanged. Report tiny-height<40 and box-overlap>=.1 cohorts plus all precision/recall/IDSW/IDF1/HOTA results.",
            "milestone": "Both clips against latest confirmed-birth candidate: missed observations <=80%, precision no more than .005 absolute lower, switches <=90%, IDF1/HOTA nondecreasing. Also report original detector controls and previous unmet targets. No automatic defaults or final/new-time reserved access.",
            "limits": "All mining/labels/pixels are TRAIN only:117092 admitted1000:1500/3500:4000 samples and117093/118576/128058. Validation118575 and exposed evaluation132831 never enter training or sampling pools. Final118577/old reserved windows unopened. GT-overlap is rectangle geometry, not visibility/occlusion truth. Negative means unmatched publisher-target context, not proof every unlabeled person is background. Fine-tune real model tensors from prior precision checkpoint; no cached feature/head-only training. Local GPU, no cloud charges. Existing weights, annotations, splits and defaults untouched.",
        },
    )


def plan():
    parent_plan()
    p = json.loads((OUT / "locked-plan.json").read_text())
    for relative, checksum in p["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Focused dataset implementation changed after lock")
    for split, checksum in p["parent_annotations_sha256"].items():
        if sha256_file(BASE / "dataset" / split / "_annotations.coco.json") != checksum:
            raise ValueError("Frozen source annotations changed")
    return p


def detector_config(p):
    c = load_config(ROOT / "configs/player-high-detail-day-118575.json").detector
    return replace(
        c,
        checkpoint_path=p["initial"]["checkpoint"],
        expected_class_names=["football_player"],
        class_map={0: "player"},
        threshold=0.1,
        class_thresholds={0: 0.1},
        tiled_class_ids=[],
    )


def mine(p):
    torch.set_num_threads(4)
    folder = OUT / "mining"
    folder.mkdir(exist_ok=False)
    data = json.loads((BASE / "dataset/train/_annotations.coco.json").read_text())
    annotations = defaultdict(list)
    for a in data["annotations"]:
        annotations[a["image_id"]].append(a)
    detector = RFDETRDetector(detector_config(p))
    cases = {k: {} for k in p["budget"]}
    raw = folder / "raw.jsonl"
    parent_ledger = {
        v["path"]: v["sha256"] for v in json.loads((BASE / "dataset-ledger.json").read_text())
    }
    with raw.open("x", encoding="utf-8") as stream:
        for index, image_spec in enumerate(data["images"]):
            match = image_spec["source_match"]
            frame = image_spec["source_frame"]
            if (
                p["sources"][match]["split"] != "train"
                or frame not in p["sources"][match]["dataset_frames"]
            ):
                raise ValueError("Validation or nonadmitted time in mining")
            path = BASE / "dataset/train" / image_spec["file_name"]
            if sha256_file(path) != parent_ledger[str(path.relative_to(BASE))]:
                raise ValueError("Source crop changed")
            pixels = cv2.imread(str(path))
            if pixels is None:
                raise ValueError("Missing source training pixels")
            rows = class_aware_nms(
                detector.detect(pixels, frame_index=frame, timestamp_seconds=frame / 25),
                iou_threshold=0.4,
            )
            a = annotations[image_spec["id"]]
            predictions = [[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence] for r in rows]
            selected = difficult_context_cases([v["bbox"] for v in a], predictions)
            ox, oy, _, _ = image_spec["source_crop_xyxy"]
            for cohort, items in selected.items():
                for which, severity in items:
                    if cohort == "negative":
                        r = rows[which]
                        box = [r.bbox.x1 + ox, r.bbox.y1 + oy, r.bbox.x2 + ox, r.bbox.y2 + oy]
                        identity = "pred-" + r.detection_id + "-" + image_spec["file_name"]
                    else:
                        annotation = a[which]
                        identity = annotation["source_track_id"]
                        x, y, w, h = annotation["bbox"]
                        box = [x + ox, y + oy, x + w + ox, y + h + oy]
                    key = (match, frame, str(identity))
                    value = {
                        "match": match,
                        "frame": frame,
                        "identity": identity,
                        "box_xyxy": box,
                        "severity": severity,
                        "cohort": cohort,
                        "mined_context": image_spec["file_name"],
                    }
                    if key not in cases[cohort] or severity > cases[cohort][key]["severity"]:
                        cases[cohort][key] = value
            stream.write(
                json.dumps(
                    {
                        "image": image_spec["file_name"],
                        "match": match,
                        "frame": frame,
                        "predictions": [r.to_dict() for r in rows],
                    }
                )
                + "\n"
            )
            if index % 100 == 0:
                write(
                    OUT / "status.json",
                    {
                        "status": "mining_training_only_hard_cases",
                        "contexts": index,
                        "total": len(data["images"]),
                        "default_changed": False,
                    },
                    exclusive=False,
                )
                print("FOCUSED MINING", index, "/", len(data["images"]), flush=True)
    chosen = []
    for cohort, budget in p["budget"].items():
        by_match = defaultdict(list)
        for value in cases[cohort].values():
            by_match[value["match"]].append(value)
        for values in by_match.values():
            values.sort(key=lambda r: (-r["severity"], r["frame"], str(r["identity"])))
        position = 0
        admitted = []
        while len(admitted) < budget:
            more = [
                values[position] for _, values in sorted(by_match.items()) if len(values) > position
            ]
            if not more:
                break
            admitted.extend(more[: budget - len(admitted)])
            position += 1
        if len(admitted) < 32:
            raise ValueError(
                f"Insufficient actual {cohort} examples, not replacing with random easy cases"
            )
        chosen.extend(admitted)
    write(folder / "selected.json", chosen)
    write(
        folder / "manifest.json",
        {
            "raw_sha256": sha256_file(raw),
            "selected_sha256": sha256_file(folder / "selected.json"),
            "available": {k: len(v) for k, v in cases.items()},
            "selected": dict(Counter(r["cohort"] for r in chosen)),
            "validation_mined": False,
        },
    )
    print("HARD CASES READY", dict(Counter(r["cohort"] for r in chosen)), flush=True)


def dataset(p):
    mining = json.loads((OUT / "mining/manifest.json").read_text())
    if sha256_file(OUT / "mining/selected.json") != mining["selected_sha256"]:
        raise ValueError("Mined cases changed")
    target = OUT / "dataset"
    target.mkdir(exist_ok=False)
    ledger, summary = [], {}
    source_ledger = {
        v["path"]: v["sha256"] for v in json.loads((BASE / "dataset-ledger.json").read_text())
    }
    data = {}
    for split in ["train", "valid"]:
        (target / split).mkdir()
        data[split] = json.loads((BASE / "dataset" / split / "_annotations.coco.json").read_text())
        for image in data[split]["images"]:
            source = BASE / "dataset" / split / image["file_name"]
            destination = target / split / image["file_name"]
            shutil.copy2(source, destination)
            if sha256_file(destination) != source_ledger[str(source.relative_to(BASE))]:
                raise ValueError("Replay or validation pixels changed")
            if split == "train":
                image["sampling_cohort"] = "replay"
            ledger.append(
                {
                    "path": str(destination.relative_to(OUT)),
                    "sha256": sha256_file(destination),
                    "split": split,
                    "match": image["source_match"],
                    "frame": image["source_frame"],
                }
            )
    chosen = json.loads((OUT / "mining/selected.json").read_text())
    grouped = defaultdict(list)
    for value in chosen:
        if p["sources"][value["match"]]["split"] != "train":
            raise ValueError("Evaluation case in focused dataset")
        grouped[value["match"], value["frame"]].append(value)
    labels = {
        match: np.loadtxt(spec["labels"], delimiter=",")
        for match, spec in p["sources"].items()
        if spec["split"] == "train"
    }
    captures = {
        match: cv2.VideoCapture(spec["video"])
        for match, spec in p["sources"].items()
        if spec["split"] == "train"
    }
    seen, serial = set(), 0
    try:
        for (match, frame), values in sorted(grouped.items()):
            cap = captures[match]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Focused source frame is misaligned")
            truth = labels[match][labels[match][:, 0] == frame]
            for value in values:
                serial += 1
                bounds = focused_bounds(
                    value["box_xyxy"],
                    width=pixels.shape[1],
                    height=pixels.shape[0],
                    cohort=value["cohort"],
                    serial=serial,
                )
                key = (match, frame, value["cohort"], tuple(bounds))
                if key in seen:
                    continue
                seen.add(key)
                left, top, right, bottom = bounds
                name = f"focused-{value['cohort']}-{match}-{frame:05d}-{serial:04d}.jpg"
                destination = target / "train" / name
                if not cv2.imwrite(
                    str(destination), pixels[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 95]
                ):
                    raise ValueError("Focused pixels not saved")
                image_id = len(data["train"]["images"]) + 1
                data["train"]["images"].append(
                    {
                        "id": image_id,
                        "file_name": name,
                        "width": right - left,
                        "height": bottom - top,
                        "source_match": match,
                        "source_frame": frame,
                        "source_crop_xyxy": bounds,
                        "sampling_cohort": value["cohort"],
                    }
                )
                for identity, box in project_player_boxes(truth, bounds):
                    data["train"]["annotations"].append(
                        {
                            "id": len(data["train"]["annotations"]) + 1,
                            "image_id": image_id,
                            "category_id": 1,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                            "source_track_id": identity,
                        }
                    )
                ledger.append(
                    {
                        "path": str(destination.relative_to(OUT)),
                        "sha256": sha256_file(destination),
                        "split": "train",
                        "match": match,
                        "frame": frame,
                        "cohort": value["cohort"],
                        "bounds": bounds,
                    }
                )
    finally:
        for cap in captures.values():
            cap.release()
    for split, value in data.items():
        path = target / split / "_annotations.coco.json"
        write(path, value)
        ledger.append({"path": str(path.relative_to(OUT)), "sha256": sha256_file(path)})
        summary[split] = {
            "images": len(value["images"]),
            "boxes": len(value["annotations"]),
            "cohorts": dict(
                Counter(v.get("sampling_cohort", "validation") for v in value["images"])
            ),
        }
    if set(summary["train"]["cohorts"]) != set(p["quota"]):
        raise ValueError("Missing hard-case cohort")
    if any(summary["train"]["cohorts"][name] < 32 for name in ["tiny", "overlap", "negative"]):
        raise ValueError("Too few unique hard contexts after deduplication")
    write(OUT / "dataset-ledger.json", ledger)
    write(OUT / "dataset-summary.json", summary)
    print("FOCUSED DATASET READY", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "mine", "dataset"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        {"mine": mine, "dataset": dataset}[stage](plan())
