"""Independently reconstruct admitted detector-crop identities from publisher boxes."""

import json

import numpy as np
from expanded_player_detector import OUT, write

from football_vision.pipeline import sha256_file


def main():
    folder = OUT / "identity/mining"
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, key in [("raw.jsonl", "raw_sha256"), ("lineage.json", "lineage_sha256")]:
        if sha256_file(folder / name) != manifest[key]:
            raise ValueError("Mined source predictions or lineage changed")
    annotations, images = {}, {}
    for split in ["train", "valid"]:
        data = json.loads((OUT / "dataset" / split / "_annotations.coco.json").read_text())
        by_id = {v["id"]: v for v in data["images"]}
        for item in data["images"]:
            key = f"dataset\\{split}\\{item['file_name']}"
            images[key] = {**item, "split": split}
            annotations[key] = []
        for row in data["annotations"]:
            image = by_id[row["image_id"]]
            key = f"dataset\\{split}\\{image['file_name']}"
            x, y, w, h = row["bbox"]
            annotations[key].append((row["source_track_id"], [x, y, x + w, y + h]))
    expected = {}
    with (folder / "raw.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            value = json.loads(line)
            image_key = value["path"].replace("/", "\\")
            image = images[image_key]
            if image["source_match"] in {"118577", "132831"}:
                raise ValueError("Sealed/evaluation-only source entered training crops")
            if (value["match"], value["frame"]) != (image["source_match"], image["source_frame"]):
                raise ValueError("Source frame and context identity mismatch")
            truth = annotations[image_key]
            rows = value["predictions"]
            a = np.asarray(
                [[r["bbox"][k] for k in ["x1", "y1", "x2", "y2"]] for r in rows], float
            ).reshape(-1, 4)
            b = np.asarray([r[1] for r in truth], float).reshape(-1, 4)
            if not len(a) or not len(b):
                continue
            overlap = np.maximum(
                0,
                np.minimum(a[:, None, 2:], b[None, :, 2:])
                - np.maximum(a[:, None, :2], b[None, :, :2]),
            ).prod(2)
            area_a, area_b = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
            iou = overlap / (area_a[:, None] + area_b[None, :] - overlap)
            for index, scores in enumerate(iou):
                target = int(scores.argmax())
                competitors = np.delete(scores, target)
                runner_up = float(competitors.max()) if len(competitors) else 0.0
                if (
                    scores[target] < 0.5
                    or scores[target] - runner_up < 0.15
                    or int(iou[:, target].argmax()) != index
                ):
                    continue
                key = (value["match"], value["frame"], truth[target][0])
                candidate = {
                    "image": image_key,
                    "prediction": rows[index],
                    "publisher_xyxy": truth[target][1],
                    "iou": float(scores[target]),
                    "split": image["split"],
                }
                if (
                    key not in expected
                    or rows[index]["confidence"] > expected[key]["prediction"]["confidence"]
                ):
                    expected[key] = candidate
    lineage = json.loads((folder / "lineage.json").read_text())
    actual_keys = {(r["match"], r["frame"], r["publisher_id"]) for r in lineage}
    if len(actual_keys) != len(lineage) or actual_keys != set(expected):
        raise ValueError("Missing, duplicate or invented player moments")
    counts = {"train": 0, "gallery": 0, "query": 0}
    for row in lineage:
        item = expected[(row["match"], row["frame"], row["publisher_id"])]
        prediction = item["prediction"]
        role = (
            "train" if item["split"] == "train" else "gallery" if row["frame"] < 2000 else "query"
        )
        if (
            row["image"].replace("/", "\\") != item["image"]
            or row["predicted_xyxy"] != [prediction["bbox"][k] for k in ["x1", "y1", "x2", "y2"]]
            or row["publisher_xyxy"] != item["publisher_xyxy"]
            or row["confidence"] != prediction["confidence"]
            or row["role"] != role
            or row["detection_id"] != prediction["detection_id"]
            or abs(row["iou"] - item["iou"]) > 1e-12
        ):
            raise ValueError("Actual detector crop does not reproduce its supervision or split")
        counts[role] += 1
    write(
        OUT / "repair-v1/mining-verification.json",
        {
            "unique_player_moments_independently_reconstructed": len(lineage),
            "counts": counts,
            "raw_and_lineage_hashes_verified": True,
            "mutual_best_margin_and_highest_confidence_selection_verified": True,
            "final_or_prospective_sources_used": False,
            "limits": "Publisher-supervised geometry reconstruction, not human verification of every player's visibility or identity.",
        },
    )
    print("MINED PLAYER IDENTITIES VERIFIED", len(lineage), counts, flush=True)


if __name__ == "__main__":
    main()
