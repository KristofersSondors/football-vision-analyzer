import csv

import numpy as np
from audit_switches_v23 import CLIPS, ROOT, match

BASE = ROOT / "selected-484"
OUT = ROOT / "temporary-v25"
OUT.mkdir(exist_ok=True)


def diagnose(m):
    x = np.load(BASE / f"{m}-clean-pred.npy")
    gt = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")["gt"].reshape(3000, 22, 6)
    ids, idx, _ = match(gt[:, :, 1:5], x)
    slots = {(int(t), int(k)): i for i, (t, *_, k) in enumerate(x)}
    events = []
    for j in range(22):
        f = np.flatnonzero(ids[:, j] >= 0)
        runs = np.split(f, np.flatnonzero(np.diff(ids[f, j])) + 1)
        for left, mid, right in zip(runs, runs[1:], runs[2:]):
            a, b = ids[left[-1], j], ids[mid[0], j]
            if ids[right[0], j] != a:
                continue
            busy = [slots[t, a] for t in mid if (t, a) in slots]
            owner = [
                int(np.where(idx[int(x[i, 0])] == i)[0][0]) + 1 if i in idx[int(x[i, 0])] else 0
                for i in busy
            ]
            events.append(
                {
                    "player": j + 1,
                    "first": left[-1],
                    "last": right[0],
                    "original": a,
                    "temporary": b,
                    "count": len(mid),
                    "span": right[0] - left[-1] - 1,
                    "busy": len(busy),
                    "other": sum(k > 0 for k in owner),
                    "before": len(left),
                    "after": len(right),
                }
            )
    return events


if __name__ == "__main__":
    for m in CLIPS:
        e = diagnose(m)
        with (OUT / f"{m}-returns.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=e[0])
            w.writeheader()
            w.writerows(e)
        print(m, len(e))
        for lim in [3, 10, 25, 3000]:
            a = [r for r in e if r["span"] <= lim]
            print(
                lim,
                len(a),
                sum(not r["busy"] for r in a),
                sum(r["other"] > 0 for r in a),
                sum(min(r["before"], r["after"]) >= 4 for r in a),
            )
        if m == "132831":
            for r in e:
                if r["span"] <= 12 and not r["busy"]:
                    print(*r.values())
