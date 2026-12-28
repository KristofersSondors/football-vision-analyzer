"""Read-only source audit; write reports/contact sheets, never training labels."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/external/hf-audit-20260911"
OUT = ROOT / "outputs/external-ball-audit-20260911"


def existing_overlap(hashes):
    """Compare frozen train/validation ledger only; never open locked test data."""
    ledger = ROOT / "data/processed/football-ball-reviewed-200-v1/checksums.sha256"
    matches = []
    for line in ledger.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if Path(path).suffix.lower() in (".jpg", ".jpeg", ".png") and digest in hashes:
            matches.append({"existing": path, "external": hashes[digest]})
    return {
        "exact_matches": matches,
        "scope": "Frozen train/valid checksum ledger only; locked test untouched",
        "limitation": "Byte hashes do not exclude re-encoded images, crops, adjacent frames or same-match leakage",
    }


def group(name):
    return (
        name.rsplit("_", 1)[0] if name.startswith(("spt_", "v", "tbd_")) else name.split("_mp4")[0]
    )


def render(name, samples, reader):
    panels = []
    for split, item, boxes in samples:
        im = cv2.imdecode(
            np.frombuffer(reader(split, item["file_name"]), np.uint8), cv2.IMREAD_COLOR
        )
        if im is None:
            raise ValueError("Cannot decode sample")
        h, w = im.shape[:2]
        scale = min(640 / w, 360 / h)
        small = cv2.resize(im, (round(w * scale), round(h * scale)))
        canvas = np.zeros((400, 640, 3), np.uint8)
        canvas[40 : 40 + small.shape[0], : small.shape[1]] = small
        for x, y, bw, bh in boxes:
            cv2.rectangle(
                canvas,
                (round(x * scale), 40 + round(y * scale)),
                (round((x + bw) * scale), 40 + round((y + bh) * scale)),
                (255, 0, 255),
                1,
            )
        cv2.putText(
            canvas, f"{split} {item['file_name'][:65]}", (5, 17), 0, 0.43, (255, 255, 255), 1
        )
        cv2.putText(
            canvas, f"{w}x{h} | ball boxes: {len(boxes)}", (5, 34), 0, 0.43, (255, 255, 255), 1
        )
        panels.append(canvas)
    for start in range(0, len(panels), 8):
        chunk = panels[start : start + 8]
        chunk += [np.zeros_like(panels[0]) for _ in range(8 - len(chunk))]
        cv2.imwrite(
            str(OUT / f"{name}-samples-{start // 8 + 1}.jpg"),
            np.vstack([np.hstack(chunk[k : k + 2]) for k in range(0, 8, 2)]),
        )


def soccana():
    report = {
        "repo": "Adit-jain/Soccana_player_ball_detection_v1",
        "revision": "9e768912f134a7d68b58ddc9db9bcd3f6fbe39b7",
        "training_admitted": False,
        "license_status": "No dataset-level license declared; upstream sources mixed",
        "yolo_ball_class": 1,
        "coco_ball_class": 2,
        "splits": {},
    }
    samples = []
    hashes = defaultdict(list)
    with ZipFile(BASE / "soccana/V1.zip") as archive:
        names = set(archive.namelist())
        for split in ("train", "test"):
            data = json.loads(archive.read(f"V1/coco_{split}_annotations/_annotations.coco.json"))
            byid = {i["id"]: i for i in data["images"]}
            balls = defaultdict(list)
            counts = Counter()
            groups = defaultdict(list)
            report.setdefault("coco_licenses", {})[split] = data.get("licenses")
            for a in data["annotations"]:
                counts[a["category_id"]] += 1
                if a["category_id"] == 2:
                    balls[a["image_id"]].append(a["bbox"])
            missing = 0
            invalid = 0
            yolo_mismatch = 0
            for item in data["images"]:
                filename = item["file_name"]
                path = f"V1/images/{split}/{filename}"
                if path not in names:
                    missing += 1
                    continue
                raw = archive.read(path)
                hashes[hashlib.sha256(raw).hexdigest()].append(f"{split}/{filename}")
                label_path = f"V1/labels/{split}/{Path(filename).stem}.txt"
                lines = (
                    archive.read(label_path).decode().splitlines() if label_path in names else []
                )
                yolo = [list(map(float, l.split())) for l in lines if l.strip()]
                if sum(int(l[0]) == 1 for l in yolo) != len(balls[item["id"]]):
                    yolo_mismatch += 1
                for x, y, w, h in balls[item["id"]]:
                    if not (
                        w > 0
                        and h > 0
                        and x >= 0
                        and y >= 0
                        and x + w <= item["width"] + 0.01
                        and y + h <= item["height"] + 0.01
                    ):
                        invalid += 1
                groups[group(filename)].append(item)
            for g, items in sorted(groups.items()):
                positive = [i for i in items if balls[i["id"]]]
                if positive:
                    samples.append(
                        (
                            split,
                            positive[len(positive) // 2],
                            balls[positive[len(positive) // 2]["id"]],
                        )
                    )
            report["splits"][split] = {
                "images": len(byid),
                "ball_boxes": counts[2],
                "ball_positive_images": sum(bool(v) for v in balls.values()),
                "images_without_ball_label": len(byid) - sum(bool(v) for v in balls.values()),
                "missing_images": missing,
                "invalid_ball_boxes": invalid,
                "yolo_coco_ball_count_mismatches": yolo_mismatch,
                "groups": {g: len(v) for g, v in groups.items()},
                "all_classes": dict(counts),
            }
        duplicates = [v for v in hashes.values() if len(v) > 1]
        report["exact_duplicate_groups"] = len(duplicates)
        cross = [v for v in duplicates if len({p.split("/")[0] for p in v}) > 1]
        report["cross_split_exact_duplicate_groups"] = len(cross)
        report["cross_split_examples"] = cross[:8]
        report["unique_image_bytes"] = len(hashes)
        render("soccana", samples[:32], lambda split, f: archive.read(f"V1/images/{split}/{f}"))
    report["sample_images_rendered"] = min(len(samples), 32)
    report["existing_data_overlap"] = existing_overlap(hashes)
    return report


def small():
    folder = BASE / "football-ball-detection/data"
    report = {
        "repo": "martinjolif/football-ball-detection",
        "revision": "1341bc97314029853764141e6f9fffca1fed8bd8",
        "training_admitted": False,
        "license_status": "Repository and export state CC BY 4.0; source-match clearance still required",
        "yolo_ball_class": 0,
        "splits": {},
    }
    samples = []
    hashes = defaultdict(list)
    for split in ("train", "valid", "test"):
        files = sorted((folder / split / "images").glob("*"))
        positives = []
        invalid = 0
        missing = 0
        boxcount = 0
        groups = Counter()
        for f in files:
            im = cv2.imread(str(f))
            if im is None:
                raise ValueError(f"Cannot decode {f}")
            h, w = im.shape[:2]
            label = folder / split / "labels" / f"{f.stem}.txt"
            if not label.exists():
                missing += 1
                continue
            boxes = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = map(float, line.split())
                if (
                    c != 0
                    or bw <= 0
                    or bh <= 0
                    or cx - bw / 2 < -0.00001
                    or cy - bh / 2 < -0.00001
                    or cx + bw / 2 > 1.00001
                    or cy + bh / 2 > 1.00001
                ):
                    invalid += 1
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])
            hashes[hashlib.sha256(f.read_bytes()).hexdigest()].append(f"{split}/{f.name}")
            groups[f.name.split("_mp4")[0]] += 1
            boxcount += len(boxes)
            if boxes:
                positives.append((split, {"file_name": f.name}, boxes))
        if positives:
            samples.extend(positives[i] for i in np.linspace(0, len(positives) - 1, 8, dtype=int))
        report["splits"][split] = {
            "images": len(files),
            "ball_boxes": boxcount,
            "ball_positive_images": len(positives),
            "images_without_ball_label": len(files) - len(positives),
            "missing_labels": missing,
            "invalid_boxes": invalid,
            "filename_video_groups": dict(groups),
        }
    report["cross_split_exact_duplicate_groups"] = sum(
        len({p.split("/")[0] for p in v}) > 1 for v in hashes.values()
    )
    report["unique_image_bytes"] = len(hashes)
    report["existing_data_overlap"] = existing_overlap(hashes)
    report["download_image_count_complete"] = (
        sum(s["images"] for s in report["splits"].values()) == 1237
    )
    render("small", samples, lambda split, f: (folder / split / "images" / f).read_bytes())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["soccana", "small"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = (soccana if args.dataset == "soccana" else small)()
    (OUT / f"{args.dataset}-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
