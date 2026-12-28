import csv
import json

import numpy as np
from audit_switches_v23 import match
from broadcast_v31 import sha
from eval_pan_v36 import labels, movement, switches
from global_reid_v39 import out
from global_reid_v39 import sources as tests
from score_large_v19 import (
    ROOT,
    BoundingBox,
    Detection,
    evaluate_identities,
    link_audit,
    transitions,
)


def evaluate():
    rows = []
    manifest = json.loads((out / "predictions.json").read_text())
    assert len(manifest) == 6
    for d, p, x, cam in tests():
        dest = out / d.name
        variants = {"baseline": x}
        for mode, digest in manifest[d.name].items():
            file = dest / (mode + ".npy")
            assert sha(file) == digest
            variants[mode] = np.load(file)
            assert np.array_equal(x[:, :6], variants[mode][:, :6])
        gt = labels(p, len(cam))
        truth = {
            f: [(j + 1, box.tolist()) for j, box in enumerate(batch) if box.any()]
            for f, batch in enumerate(gt)
        }
        speed, zoom = movement(cam)
        audit = {}
        for k, y in variants.items():
            records = [
                Detection(
                    str(i),
                    int(f),
                    f / 25,
                    "player",
                    float(c),
                    BoundingBox(l, t, r, b),
                    track_id=int(tid),
                )
                for i, (f, l, t, r, b, c, tid) in enumerate(y)
            ]
            m = evaluate_identities(
                records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
            )
            ids, idx, _ = match(gt, y)
            ev = transitions(y, idx)
            sw = set(switches(ids))
            assert len(sw) == m["IDSW"] and (idx >= 0).sum() == m["CLR_TP"]
            if k == "baseline":
                old = ev
                original = sw
                initial = idx
            a = link_audit(y, idx, x)
            a["fixed"] = link_audit(y, initial, x)
            a["new"] = {
                key: sorted({tuple(z[:4]) for z in v} - {tuple(z[:4]) for z in old[key]})
                for key, v in ev.items()
            }
            a["removed_switches"] = sorted(original - sw)
            a["added_switches"] = sorted(sw - original)
            audit[k] = a
            row = dict(
                clip=d.name,
                mode=k,
                **{j: m[j] for j in ("IDSW", "IDF1", "HOTA", "CLR_TP", "CLR_FP", "CLR_FN")},
                precision=m["CLR_TP"] / len(y),
                recall=m["CLR_TP"] / (m["CLR_TP"] + m["CLR_FN"]),
                pan=int(sum(speed[b] >= 4 for _, b, _ in sw)),
                zoom=int(sum(zoom[b] >= 0.002 for _, b, _ in sw)),
                changed=int((idx != initial).sum()),
                added=len(sw - original),
                fixed_conflict=sum(
                    a["fixed"][field].get("conflict", 0) for field in ("direct", "window")
                ),
                direct_unknown=a["direct"].get("unknown", 0),
                window_unknown=a["window"].get("unknown", 0),
                direct_wrong=a["direct"].get("conflict", 0),
                window_wrong=a["window"].get("conflict", 0),
                edges=len(a["links"]),
                new_conflicts=sum(map(len, a["new"].values())),
            )
            rows.append(row)
            print(
                d.name[-3:],
                k,
                m["IDSW"],
                round(m["IDF1"], 4),
                a["direct"],
                a["window"],
                row["new_conflicts"],
                row["changed"],
                row["added"],
                flush=True,
            )
        (dest / "audit.json").write_text(json.dumps(audit, indent=2))
    assert {r["clip"][-3:]: r["IDSW"] for r in rows if r["mode"] == "baseline"} == {
        "010": 15,
        "011": 56,
        "007": 6,
        "009": 18,
        "004": 41,
        "600": 23,
    }
    assert sum(r["IDSW"] for r in rows if r["mode"] == "baseline") == 159
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    evaluate()
