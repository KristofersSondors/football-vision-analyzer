"""Reconstruct every publisher label/crop before isolated player-detector training."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from pilot_football_player_detector import OUT, crop_boxes

from football_vision.pipeline import sha256_file


def main():
    target = OUT / "dataset-verification"
    target.mkdir(exist_ok=False)
    plan = json.loads((OUT / "locked-plan.json").read_text())
    ledger = json.loads((OUT / "dataset-ledger.json").read_text())
    for entry in ledger:
        if sha256_file(OUT / entry["path"]) != entry["sha256"]:
            raise ValueError("Frozen dataset checksum differs")
    train = json.loads((OUT / "dataset/train/_annotations.coco.json").read_text())
    valid = json.loads((OUT / "dataset/valid/_annotations.coco.json").read_text())
    train_matches = {i["source_match_id"] for i in train["images"]}
    valid_matches = {i["source_match_id"] for i in valid["images"]}
    if (
        train_matches & valid_matches
        or train_matches != {"117092", "118576"}
        or valid_matches != {"118575"}
    ):
        raise ValueError("Match-level split violation")
    verified, tiles = 0, []
    for match, spec in plan["sources"].items():
        if any(sha256_file(Path(spec[k])) != spec[k + "_sha256"] for k in ["video", "labels"]):
            raise ValueError("Original publisher source changed")
        truth = np.loadtxt(spec["labels"], delimiter=",")
        data = train if spec["split"] == "train" else valid
        images = sorted(
            [i for i in data["images"] if i["source_match_id"] == match],
            key=lambda i: (i["source_frame_index"], i["id"]),
        )
        annotations = {
            i["id"]: [a for a in data["annotations"] if a["image_id"] == i["id"]] for i in images
        }
        capture = cv2.VideoCapture(spec["video"])
        current, source = None, None
        examples = {False: 0, True: 0}
        try:
            for item in images:
                frame = item["source_frame_index"]
                if current != frame:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, source = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Source frame missing/misaligned")
                    current = frame
                bounds = item["source_crop_xyxy"]
                expected = crop_boxes(truth[truth[:, 0] == frame], bounds)
                actual = [(a["source_track_id"], a["bbox"]) for a in annotations[item["id"]]]
                if expected != actual or any(
                    a["category_id"] != 1 for a in annotations[item["id"]]
                ):
                    raise ValueError("Exported player boxes differ from publisher geometry")
                left, top, right, bottom = bounds
                crop = source[top:bottom, left:right]
                ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                filename = OUT / "dataset" / spec["split"] / item["file_name"]
                if not ok or hashlib.sha256(encoded.tobytes()).hexdigest() != sha256_file(filename):
                    raise ValueError("Native image crop is not reproducible from source video")
                positive = bool(expected)
                if examples[positive] < 3:
                    examples[positive] += 1
                    visual = cv2.imread(str(filename))
                    for _, (x, y, w, h) in expected:
                        cv2.rectangle(
                            visual,
                            (round(x), round(y)),
                            (round(x + w), round(y + h)),
                            (255, 255, 0),
                            2,
                        )
                    tile = np.full((290, 420, 3), 20, np.uint8)
                    tile[30:286, 18:402] = cv2.resize(visual, (384, 256))
                    cv2.putText(
                        tile,
                        f"{spec['split']} {match} f{frame} boxes={len(expected)}",
                        (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (240, 240, 240),
                        1,
                    )
                    tiles.append(tile)
                verified += 1
        finally:
            capture.release()
    while len(tiles) % 3:
        tiles.append(np.full((290, 420, 3), 20, np.uint8))
    cv2.imwrite(
        str(target / "publisher-crop-contact-sheet.jpg"),
        np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]),
    )
    (target / "verification.json").write_text(
        json.dumps(
            {
                "verified_images": verified,
                "exact_source_reencoded_jpegs": True,
                "all_labels_recomputed_from_publisher_mot": True,
                "match_split_disjoint": True,
                "final_reserve_opened": False,
                "new_user_review_claimed": False,
                "dataset_ledger_sha256": sha256_file(OUT / "dataset-ledger.json"),
            },
            indent=2,
        )
    )
    print("VERIFIED PUBLISHER CROPS:", verified, flush=True)


if __name__ == "__main__":
    main()
