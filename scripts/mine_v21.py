"""Mine unmatched COCO person predictions on training crops only."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from run_large_v18 import BASE, ROOT, WEIGHT, sha

OUT = ROOT / "hard-large-v21"
TRAIN = {"117092", "117093", "118576"}
VALID = {"128058"}
SRC = BASE / "dataset/train"
ANN = "_annotations.coco.json"


def mine(images, anns):
    from rfdetr import RFDETRLarge

    torch.set_num_threads(3)
    assert sha(WEIGHT) == json.loads((ROOT / "football-large-v19/plan.json").read_text())["weight"]
    detector = RFDETRLarge(resolution=896, pretrain_weights=str(WEIGHT.resolve()))
    detector.inference(dtype=torch.float16, batch_size=4)
    hits = []
    for i in range(0, len(images), 4):
        batch = images[i : i + 4]
        imgs = [
            cv2.cvtColor(cv2.imread(str(SRC / r["file_name"])), cv2.COLOR_BGR2RGB) for r in batch
        ]
        with torch.inference_mode():
            results = detector.predict((imgs + [imgs[-1]] * 3)[:4], threshold=0.45)
        for r, p in zip(batch, results):
            for box, c, k in zip(p.xyxy, p.confidence, p.class_id):
                l, t, b, d = map(float, box)
                if k != 1 or min(l, t, r["width"] - b, r["height"] - d) < 8 or d - t < 16:
                    continue
                if any(
                    l < x + w + 5 and b > x - 5 and t < y + h + 5 and d > y - 5
                    for x, y, w, h in [a["bbox"] for a in anns[r["id"]]]
                ):
                    continue
                hits.append([float(c), r["id"], [l, t, b, d]])
        if i % 200 == 0:
            print(i, len(hits), flush=True)
    return sorted(hits, reverse=True)


def main():
    OUT.mkdir(exist_ok=True)
    data = json.loads((SRC / ANN).read_text())
    images = {r["id"]: r for r in data["images"]}
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    hashes = {
        Path(r["path"]).name: r["sha256"]
        for r in json.loads((BASE / "dataset-ledger.json").read_text())
    }
    assert TRAIN.isdisjoint(VALID | {"118575", "132831"}) and not VALID & {"118575", "132831"}
    assert {r["source_match"] for r in images.values()} == TRAIN | VALID
    for r in images.values():
        assert sha(SRC / r["file_name"]) == hashes[r["file_name"]]
    train = [r for r in images.values() if r["source_match"] in TRAIN]
    val = [r for r in images.values() if r["source_match"] in VALID]
    assert not {hashes[r["file_name"]] for r in train} & {hashes[r["file_name"]] for r in val}
    cache = OUT / "negatives.json"
    if not cache.exists():
        cache.write_text(json.dumps(mine(train, anns)))
    ids = list(dict.fromkeys(i for _, i, _ in json.loads(cache.read_text())))[:150]
    assert ids and all(images[i]["source_match"] in TRAIN for i in ids)
    for split, records in [("train", train + [images[i] for i in ids]), ("valid", val)]:
        path = OUT / "dataset" / split
        path.mkdir(parents=True, exist_ok=True)
        out = dict(data, images=[], annotations=[])
        for j, r in enumerate(records, 1):
            name = str(j) + "-" + r["file_name"]
            if not (path / name).exists():
                (path / name).hardlink_to(SRC / r["file_name"])
            assert sha(path / name) == hashes[r["file_name"]]
            out["images"].append(dict(r, id=j, file_name=name))
            for a in anns[r["id"]]:
                out["annotations"].append(dict(a, id=len(out["annotations"]) + 1, image_id=j))
        (path / ANN).write_text(json.dumps(out))
        print(split, len(records), len(out["annotations"]), len(ids))


if __name__ == "__main__":
    main()
