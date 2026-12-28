"""Quarantine the research-only SoccerSum download for an external false-object audit.

Does not add anything to training or mark publisher labels human-reviewed.
"""

import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/external/soccersum-research-evaluation-v1"
OUT = ROOT / "outputs/soccersum-external-audit-v1"
ARCHIVE = DEST / "Eliteserien.zip"


def main():
    md5 = hashlib.md5(usedforsecurity=False)
    with ARCHIVE.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
    if md5.hexdigest() != "1b483fbdd43da937d1914a03da9e0ae9":
        raise ValueError("Publisher archive checksum mismatch")
    target = DEST / "coco/valid"
    target.mkdir(parents=True, exist_ok=False)
    OUT.mkdir(parents=True, exist_ok=False)
    known_hashes = {
        line.split()[0]
        for line in (
            ROOT / "data/processed/football-ball-post-infactory-focused-v1/checksums.sha256"
        )
        .read_text()
        .splitlines()
    }
    images, annotations, objects = [], [], []
    exact_overlap = []
    class_counts = Counter()
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        if len(members) != 2250 or sum(p.file_size for p in members) > 300_000_000:
            raise ValueError("Unexpected archive inventory")
        for item in members:
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                raise ValueError("Unsafe archive path")
        frame_names = sorted(
            p.filename for p in members if "/frames/" in p.filename and p.filename.endswith(".jpg")
        )
        for iid, name in enumerate(frame_names, 1):
            raw = archive.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in known_hashes:
                exact_overlap.append(name)
            px = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if px is None:
                raise ValueError(f"Cannot decode {name}")
            height, width = px.shape[:2]
            path = PurePosixPath(name)
            year, sequence = path.parts[1], path.parts[3]
            filename = f"{year}-{path.name}"
            (target / filename).write_bytes(raw)
            image = {
                "id": iid,
                "file_name": filename,
                "width": width,
                "height": height,
                "source_sequence": f"{year}-{sequence}",
                "source_frame_index": int(path.stem.split("_")[-1]),
                "source_file": name,
                "image_sha256": digest,
                "review_status": "unreviewed",
                "review_source": "external_publisher_unverified",
                "training_admitted": False,
            }
            images.append(image)
            label = name.replace("/frames/", "/detection/").removesuffix(".jpg") + ".txt"
            for line in archive.read(label).decode("utf-8").splitlines():
                values = line.split()
                if len(values) != 5:
                    raise ValueError(f"Invalid detection row: {label}")
                cls = int(values[0])
                cx, cy, w, h = map(float, values[1:])
                if (
                    cls not in range(8)
                    or not all(math.isfinite(v) for v in [cx, cy, w, h])
                    or w <= 0
                    or h <= 0
                ):
                    raise ValueError(f"Invalid detection geometry: {label}")
                left, top = (cx - w / 2) * width, (cy - h / 2) * height
                right, bottom = (cx + w / 2) * width, (cy + h / 2) * height
                if min(left, top) < -1 or right > width + 1 or bottom > height + 1:
                    raise ValueError(f"Out-of-bounds detection: {label}")
                box = [
                    max(0, left),
                    max(0, top),
                    min(width, right) - max(0, left),
                    min(height, bottom) - max(0, top),
                ]
                class_counts[cls] += 1
                objects.append({"image_id": iid, "source_class_id": cls, "bbox": box})
                if cls == 3:
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": iid,
                            "category_id": 1,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                        }
                    )
    if len(images) != 750 or exact_overlap:
        raise ValueError(f"Unexpected count/overlap: {len(images)}, {exact_overlap}")
    coco = {
        "info": {
            "description": "SoccerSum external research evaluation; publisher labels UNREVIEWED",
            "annotation_status": "external_unreviewed",
            "training_admitted": False,
            "commercial_use_allowed": False,
        },
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    }
    _write_json_atomic(target / "_annotations.coco.json", coco)
    _write_json_atomic(DEST / "all-objects.json", objects)
    manifest = {
        "source": "https://zenodo.org/records/10612084",
        "publisher": "https://datasets.simula.no/soccersum/",
        "archive_md5": md5.hexdigest(),
        "archive_sha256": sha256_file(ARCHIVE),
        "terms": "Research and education only; competitions and commercial use need prior written permission.",
        "citation": "Houshmand Sarkhoosh et al. The SoccerSum Dataset, MMSys 2024, DOI:10.1145/3625468.3652180",
        "training_admitted": False,
        "role": "external-development-evaluation-only",
        "images": len(images),
        "ball_boxes": len(annotations),
        "source_sequences": len({im["source_sequence"] for im in images}),
        "ball_absent_published_images": len(images) - len({a["image_id"] for a in annotations}),
        "source_class_counts": dict(class_counts),
        "exact_training_validation_image_matches": exact_overlap,
        "limitations": [
            "Absence of exact byte overlap does not prove match-level disjointness.",
            "Frame order available but source fps/spacing unverified; no continuous-video claims.",
            "Missing ball labels are not reviewed negative ground truth.",
        ],
    }
    _write_json_atomic(DEST / "provenance.json", manifest)
    # One representative full-frame overview per source sequence.
    representatives = {}
    for im in images:
        representatives.setdefault(im["source_sequence"], im)
    for offset in range(0, len(representatives), 12):
        sheet = np.full((3 * 205, 4 * 320, 3), 20, np.uint8)
        for j, im in enumerate(list(representatives.values())[offset : offset + 12]):
            px = cv2.imread(str(target / im["file_name"]))
            px = cv2.resize(px, (320, 180))
            card = np.full((205, 320, 3), 20, np.uint8)
            card[25:] = px
            cv2.putText(
                card,
                f"{im['source_sequence']} id={im['id']}",
                (5, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (240, 240, 240),
                1,
            )
            sheet[j // 4 * 205 : (j // 4 + 1) * 205, j % 4 * 320 : (j % 4 + 1) * 320] = card
        cv2.imwrite(str(OUT / f"sources-{offset + 1:03}.jpg"), sheet)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
