"""Report only, no model fitting or selection."""

import csv
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict

import numpy as np
from audit_switches_v23 import iou
from compare47 import Path, d, folder, labels, lock, match, out, p, w

lock()
dest = Path(os.environ["DELIVER"])
gt = labels(p, 750)
data = json.loads((d / "SNGS-033/Labels-GameState.json").read_text())
frames = {j["image_id"]: int(j["file_name"][:-4]) - 1 for j in data["images"]}
refs = defaultdict(list)
keeper = set()
for obj in data["annotations"]:
    if obj["category_id"] == 2:
        keeper.add(obj["track_id"])
    if obj["category_id"] != 3:
        continue
    b = obj["bbox_image"]
    refs[frames[obj["image_id"]]].append(
        np.array([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]) * 2 / 3
    )
ids = np.unique(np.loadtxt(p / "gt.txt", delimiter=",")[:, 1])
cols = np.isin(ids, list(keeper))
rows = list(csv.DictReader((out / "results.csv").open()))
assert [r["mode"] for r in rows] == ["baseline", "v46"]
lines = [
    "# Sixth broadcast | SoccerNet SNGS-033",
    "",
    "Frozen v44 and v46 on the full 30-second excerpt, 750 frames at 25 fps. The first sequence in the SoccerNet Game State Reconstruction 2024 validation archive was selected before inference. No threshold or model changes. No previous use found in the project records checked. Exposure during external pretraining is unknown.",
    "",
    "[Official dataset](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024) · [Task description](https://www.soccer-net.org/tasks/game-state-reconstruction)",
    "",
    "Both arms used the same detector, tracker and camera processing. Frames were resized from 1920 × 1080 to 1280 × 720, with boxes scaled by the same factor. Players and goalkeepers count as targets. Officials and the ball are excluded. TrackEval CLEAR matching uses IoU 0.5. The comparison uses the full v46 fit trained on five prior fixtures.",
    "",
    "| Model | Precision | Recall | TP | FP | FN | ID switches | IDF1 | HOTA | Keeper boxes matched |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
diag = {}
for r, name in zip(rows, ["v44", "v46"]):
    x = np.load(folder / ("v44.npy" if name == "v44" else "tracks.npy"))
    _, idx, _ = match(gt, x)
    hits = np.zeros(len(x), bool)
    hits[idx[idx >= 0]] = True
    assert hits.sum() == int(r["CLR_TP"]) and (~hits).sum() == int(r["CLR_FP"])
    assert int(r["CLR_FN"]) + hits.sum() == gt.any(axis=2).sum() == 6753
    vals = [
        name,
        *[f"{float(r[k]):.2%}" for k in ["precision", "recall"]],
        *[r[k] for k in ["CLR_TP", "CLR_FP", "CLR_FN", "IDSW"]],
        *[f"{float(r[k]):.2%}" for k in ["IDF1", "HOTA"]],
        f"{(idx[:, cols] >= 0).sum()} / {gt[:, cols].any(axis=2).sum()}",
    ]
    lines.append("| " + " | ".join(vals) + " |")
    count = Counter()
    for box in x[~hits]:
        t = int(box[0])
        b = box[None, 1:5]
        ov = iou(gt[t], b).max()
        ref = iou(np.array(refs[t]), b).max() if refs[t] else 0
        count[
            "referee"
            if ref >= 0.5
            else "duplicate"
            if ov >= 0.5
            else "near"
            if ov >= 0.2
            else "other"
        ] += 1
    diag[name] = dict(count)
    print(vals, count)
a, b = rows
passed = (
    float(b["precision"]) >= 0.95
    and int(b["CLR_TP"]) >= int(a["CLR_TP"])
    and int(b["IDSW"]) <= int(a["IDSW"])
    and all(int(b[k]) == 0 for k in ["new_conflicts", "edges", "added", "lost"])
)
lines += [
    "",
    "## Decision",
    "",
    ("Passed" if passed else "Did not pass")
    + " the combined target of at least 95% precision, no recall loss, no extra switches and no new incorrect joins.",
    "",
    f"v46 removed {b['removed']} boxes. The audit found {b['changed']} changed assignments, {b['lost']} lost matches, {b['added']} added switches, {b['edges']} new links and {b['new_conflicts']} new identity conflicts. Existing errors may remain.",
    "",
    "## Remaining false positives",
    "",
    "These categories describe overlap and do not establish the underlying cause. Referee matches have priority over player overlap.",
    "",
]
for name, c in diag.items():
    lines.append(
        f"- {name} had {c.get('referee', 0)} boxes overlapping a referee at IoU ≥ 0.5, {c.get('duplicate', 0)} overlapping a player at ≥ 0.5, {c.get('near', 0)} at 0.2 to < 0.5, and {c.get('other', 0)} with less player overlap."
    )
lines += [
    "",
    "To fit GPU memory, each full frame and six tiles were processed sequentially with batch size one. This can cause small numerical differences from earlier batched runs. Both arms share the same detections. The keeper count measures matched detections, independent of role classification. The result covers this excerpt only. The archive includes evaluation scripts, predictions, audit and manifests. Replay requires the existing checkout, local model weights and source data.",
]
report = dest / "sixth-match-v46.md"
report.write_text("\n".join(lines) + "\n", encoding="utf8")
shutil.copyfile(out / "results.csv", dest / "sixth-match-v46.csv")
z = dest / "sixth-match-v46.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as a:
    for f in out.rglob("*"):
        if f.is_file():
            a.write(f, f.relative_to(w))
    for f in [
        *Path("experiments/v47").glob("*.py"),
        Path("experiments/v47/run.ps1"),
        Path("experiments/v47/serial.ps1"),
        Path("experiments/v46/filter46.py"),
    ]:
        a.write(f)
    for f in [
        d / "protocol.json",
        p / "plan.json",
        p / "infer_serial.py",
        w / "predict_v47.py",
        report,
    ]:
        a.write(f, f.name)
with zipfile.ZipFile(z) as a:
    assert a.testzip() is None
