"""Verify the stored model pairs and all v44 to v46 tracking gates."""

import csv
import json

import joblib
import numpy as np
from filter46 import select
from fit import keepers, manifest, out, roles, root
from prepare import Path, sha


def verify():
    rows = list(csv.DictReader((root / "results.csv").open()))
    assert len(rows) == 27
    old = []
    for mode in ["crossfit", "refit"]:
        found = set()
        for n, m in manifest.items():
            d = root / n
            a = dict(np.load(d / "data.npz"))
            x = a["x"]
            assert sha(Path(m["path"])) == m["sha256"]
            assert np.array_equal(x, np.load(m["path"]))
            fold = n[:-5] if mode == "crossfit" else "full"
            rf, W = joblib.load(root / (fold + ".joblib"))
            s = roles(x, a["f"], a["z"], W)
            keep, lab = select(x, a["g"], a["z"], rf.predict_proba(a["g"])[:, 1], s)
            assert np.array_equal(keep, np.load(d / (mode + ".npy")))
            assert np.array_equal(x[keep], np.load(d / (mode + "_tracks.npy")))
            assert a["hits"][keep].sum() == a["hits"].sum()
            found.update((n, k) for k, v in lab.items() if v == "keeper")
            if mode == "crossfit":
                for name, k in sorted(keepers):
                    if name != n:
                        continue
                    t = x[:, 6] == k
                    scores = [
                        np.median(
                            roles(x[t], a["f"][t], a["z"][t], np.load(p.with_suffix(".npy"))), 0
                        )
                        for p in sorted(out.glob("*.joblib"))
                    ]
                    old.append(
                        [
                            name,
                            k,
                            int(np.argmax(np.mean(scores, 0))),
                            int(np.argmax(np.median(s[t], 0))),
                            lab[k],
                        ]
                    )
            result = {r["mode"]: r for r in rows if r["clip"] == n}
            b, r = result["baseline"], result[mode]
            assert all(b[k] == r[k] for k in ["CLR_TP", "CLR_FN", "IDSW"])
            assert all(
                int(r[k]) == 0 for k in ["changed", "lost", "added", "edges", "new_conflicts"]
            )
            assert int(b["CLR_FP"]) - int(r["CLR_FP"]) == int(r["removed"])
        assert found == keepers
    (root / "keeper_check.json").write_text(json.dumps(old, indent=2))
    print(old)


if __name__ == "__main__":
    verify()
