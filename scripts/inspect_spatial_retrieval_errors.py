"""Post-hoc native-crop error examples, never training or runtime supervision."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pilot_spatial_player_reid as pilot

from football_vision.pipeline import sha256_file
from football_vision.tracking.spatial_visibility import clear_crop_bands


def main():
    plan = pilot.checked_plan()
    target = pilot.OUT / "error-inspection"
    target.mkdir(exist_ok=False)
    visibility = pilot.OUT / "visibility-followup/comparison.json"
    result = json.loads(visibility.read_text())["retrieval"]["trained-masked"]
    prediction = np.asarray(result["predictions"])
    _, caches = pilot.read_caches()
    query, gallery = caches["118575-query"], caches["118575-gallery"]
    record = json.loads((pilot.OUT / "features/manifest.json").read_text())
    qrows = json.loads(Path(record["118575-query"]["lineage"]).read_text())
    grows = json.loads(Path(record["118575-gallery"]["lineage"]).read_text())
    correct = prediction == query["identities"]
    source = plan["sources"]["118575"]
    truth = np.loadtxt(source["labels"], delimiter=",")
    capture = cv2.VideoCapture(source["video"])
    dimensions = (int(capture.get(3)), int(capture.get(4)))
    masks = np.empty((len(qrows), 4), bool)
    for frame in sorted(set(query["frames"].tolist())):
        rows = truth[truth[:, 0] == frame]
        indices = np.flatnonzero(query["frames"] == frame)
        if not np.array_equal(rows[:, 1], query["identities"][indices]):
            raise ValueError("Inspection crop lineage no longer aligns")
        masks[indices] = clear_crop_bands(
            np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]), image_size=dimensions
        )
    groups = defaultdict(lambda: {"correct": 0, "total": 0})
    for i, row in enumerate(qrows):
        height = row["bbox_xywh"][3]
        height_group = (
            "height<40" if height < 40 else "height40-79" if height < 80 else "height>=80"
        )
        for group in [
            height_group,
            "any-band-excluded" if not masks[i].all() else "all-bands-clear",
        ]:
            groups[group]["correct"] += int(correct[i])
            groups[group]["total"] += 1
    chosen, used = [], set()
    for i in np.flatnonzero(~correct):
        identity = int(query["identities"][i])
        if identity not in used:
            chosen.append(int(i))
            used.add(identity)
        if len(chosen) == 8:
            break
    panels, examples = [], []

    def crop(row):
        capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame"])
        ok, image = capture.read()
        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != row["frame"] + 1:
            raise ValueError("Inspection source seek failed")
        x, y, w, h = row["bbox_xywh"]
        pixels = image[
            max(0, int(y)) : min(image.shape[0], int(np.ceil(y + h))),
            max(0, int(x)) : min(image.shape[1], int(np.ceil(x + w))),
        ]
        scale = min(160 / pixels.shape[1], 180 / pixels.shape[0])
        return cv2.resize(
            pixels,
            (round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)),
            interpolation=cv2.INTER_NEAREST,
        )

    try:
        for index in chosen:
            query_id, wrong_id = int(query["identities"][index]), int(prediction[index])
            exemplar_indices = [
                max(
                    np.flatnonzero(gallery["identities"] == identity),
                    key=lambda j: grows[j]["bbox_xywh"][3],
                )
                for identity in [query_id, wrong_id]
            ]
            rows = [qrows[index]] + [grows[int(j)] for j in exemplar_indices]
            labels = [
                f"Query GT{query_id}: f{rows[0]['frame']}",
                f"Correct reference GT{query_id}",
                f"Predicted reference GT{wrong_id}",
            ]
            panel = np.full((248, 600, 3), 22, np.uint8)
            for col, (row, label) in enumerate(zip(rows, labels, strict=True)):
                pixels = crop(row)
                left = col * 200 + (200 - pixels.shape[1]) // 2
                panel[35 : 35 + pixels.shape[0], left : left + pixels.shape[1]] = pixels
                cv2.putText(
                    panel,
                    label,
                    (col * 200 + 5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    (235, 235, 235),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    panel,
                    f"native {row['bbox_xywh'][2]:.0f}x{row['bbox_xywh'][3]:.0f}px",
                    (col * 200 + 5, 238),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )
            panels.append(panel)
            examples.append(
                {
                    "query_index": index,
                    "query": rows[0],
                    "predicted_identity": wrong_id,
                    "reference_exemplars": rows[1:],
                    "note": "Largest-height gallery exemplars for visual diagnosis, not the prototype itself or a second model prediction. GT labels appear only in this post-hoc diagnostic.",
                }
            )
    finally:
        capture.release()
    atlas = np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)])
    image_path = target / "native-retrieval-errors.jpg"
    if not cv2.imwrite(str(image_path), atlas):
        raise ValueError("Cannot save error diagnostic")
    (target / "diagnosis.json").write_text(
        json.dumps(
            {
                "groups": dict(groups),
                "examples": examples,
                "source_result_sha256": sha256_file(visibility),
                "image_sha256": sha256_file(image_path),
                "limits": "Eight deterministically selected failed query identities from exposed validation, with enlarged real pixels, not synthetic enhancement. Non-independent examples and size/overlap slices are descriptive, not causal or statistical generalisation evidence. No labels or predictions are changed.",
            },
            indent=2,
        )
    )
    print(json.dumps(dict(groups)), flush=True)


if __name__ == "__main__":
    main()
