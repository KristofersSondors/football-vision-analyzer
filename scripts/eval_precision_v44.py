import csv
import json

import numpy as np
from audit_switches_v23 import match
from broadcast_v31 import sha
from eval_pan_v36 import labels, movement, switches
from predict_v44 import clips as tests
from predict_v44 import out
from score_large_v19 import (
    ROOT,
    BoundingBox,
    Detection,
    evaluate_identities,
    transitions,
)


def evaluate(root=out, source=tests, expected=8):
    rows = []
    manifest = json.loads((root / "predictions.json").read_text())
    assert len(manifest) == expected
    for d, p, x, cam in source():
        dest = root / d.name
        variants = {"baseline": np.arange(len(x))}
        for mode, digest in manifest[d.name].items():
            file = dest / (mode + ".npy")
            assert sha(file) == digest
            variants[mode] = np.load(file)
            assert np.all(np.diff(variants[mode]) > 0)
        gt = labels(p, len(cam))
        truth = {
            f: [(j + 1, box.tolist()) for j, box in enumerate(batch) if box.any()]
            for f, batch in enumerate(gt)
        }
        speed, zoom = movement(cam)
        audit = {}
        for k, keep in variants.items():
            y = x[keep]

            # Every surviving link must already have been present in the baseline.
            def edges(rows, original):
                last = {}
                for row, index in zip(rows, original):
                    key = row[6]
                    if key in last:
                        yield (last[key], index)
                    last[key] = index

            new_links = set(edges(y, keep)) - set(edges(x, range(len(x))))
            assert not new_links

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
            idx[idx >= 0] = keep[idx[idx >= 0]]
            sw = set(switches(ids))
            assert len(sw) == m["IDSW"] and (idx >= 0).sum() == m["CLR_TP"]
            if k == "baseline":
                old = ev
                original = sw
                initial = idx
            a = {"links": list(new_links)}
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
                lost=int(((initial >= 0) & (idx < 0)).sum()),
                removed=len(x) - len(y),
                edges=len(a["links"]),
                new_conflicts=sum(map(len, a["new"].values())),
            )
            rows.append(row)
            print(
                d.name[-3:],
                k,
                m["IDSW"],
                round(m["IDF1"], 4),
                row["removed"],
                row["lost"],
                row["new_conflicts"],
                row["changed"],
                row["added"],
                flush=True,
            )
        (dest / "audit.json").write_text(json.dumps(audit, indent=2))
    if expected == 8:
        assert {r["clip"][-3:]: r["IDSW"] for r in rows if r["mode"] == "baseline"} == {
            "010": 14,
            "011": 48,
            "007": 3,
            "009": 15,
            "004": 37,
            "053": 35,
            "067": 17,
            "600": 21,
        }
        assert sum(r["IDSW"] for r in rows if r["mode"] == "baseline") == 190
    with (root / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    evaluate()
