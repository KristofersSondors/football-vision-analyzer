"""Stage external labels without admitting them to the reviewed training registry."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/hf-audit-20260911/football-ball-detection"
OUTPUT = ROOT / "data/external/staged-football-ball-detection-v1"


def convert_box(values, width, height):
    if len(values) != 5 or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid YOLO row")
    category, cx, cy, bw, bh = values
    if category != 0 or bw <= 0 or bh <= 0:
        raise ValueError("Invalid class or extent")
    x, y = cx - bw / 2, cy - bh / 2
    if min(x, y) < -1e-5 or max(cx + bw / 2, cy + bh / 2) > 1 + 1e-5:
        raise ValueError("Box outside image")
    return [x * width, y * height, bw * width, bh * height]


def main():
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite an existing staged batch")
    images, annotations, groups = [], [], Counter()
    hashes = set()
    for split in ("train", "valid", "test"):
        for path in sorted((SOURCE / "data" / split / "images").glob("*.jpg")):
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in hashes:
                raise ValueError("Exact duplicate image")
            hashes.add(digest)
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Undecodable image: {path.name}")
            height, width = frame.shape[:2]
            label = path.parent.parent / "labels" / (path.stem + ".txt")
            group = path.name.split("_mp4")[0]
            groups[group] += 1
            image_id = len(images) + 1
            images.append(
                dict(
                    id=image_id,
                    file_name=path.relative_to(ROOT).as_posix(),
                    width=width,
                    height=height,
                    sha256=digest,
                    source_video_group=group,
                    source_match_id=None,
                    publisher_split=split,
                    assigned_split="quarantine",
                    label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                )
            )
            for row in label.read_text().splitlines():
                if not row.strip():
                    continue
                bbox = convert_box(list(map(float, row.split())), width, height)
                annotations.append(
                    dict(
                        id=len(annotations) + 1,
                        image_id=image_id,
                        category_id=1,
                        bbox=bbox,
                        area=bbox[2] * bbox[3],
                        iscrowd=0,
                        review_status="external_unreviewed",
                    )
                )
    if len(images) != 1237 or len(annotations) != 1237 or len(groups) != 14:
        raise ValueError("Pinned dataset counts differ from audit")
    manifest = dict(
        schema_version=1,
        training_admitted=False,
        source_repo="martinjolif/football-ball-detection",
        revision="1341bc97314029853764141e6f9fffca1fed8bd8",
        declared_license="CC-BY-4.0",
        attribution="Football project, football-ball-detection Dataset, Roboflow Universe, 2025; Hugging Face mirror by martinjolif",
        source_url="https://universe.roboflow.com/football-project-pifbc/football-ball-detection-rejhg-tl9ep",
        modifications="YOLO normalized class 0 converted to COCO pixel boxes, class 1; source files unchanged",
        file_name_base="project_root",
        images=len(images),
        annotations=len(annotations),
        source_groups=dict(groups),
        admission_blocks=[
            "Resolve source match identities and held-out match overlap",
            "Review tiny/occluded labels at native resolution",
            "Record provenance clearance and group-level split assignment",
        ],
        policy="Never split frames from the same match between train and evaluation; publisher splits are provenance only",
    )
    OUTPUT.mkdir(parents=True)
    for name, obj in [
        ("manifest.json", manifest),
        (
            "annotations.coco.json",
            dict(images=images, annotations=annotations, categories=[dict(id=1, name="ball")]),
        ),
    ]:
        (OUTPUT / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
