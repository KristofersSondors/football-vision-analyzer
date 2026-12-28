import json
from pathlib import Path

import cv2
import numpy as np
from train_v44 import base, geometry, inputs, labels, match, out, sha

from football_vision.tracking import pitch_roles
from football_vision.tracking.observed_gap_trial import group

root = base / "pitch-v46"
manifest = json.loads((out / "candidate.json").read_text())


def fifth_input():
    n = "v_2QhNRucNC7E_c017"
    d = base / "validation-v45" / n
    x = np.load(d / "run.npy")
    f = np.load(d / "turf.npy")
    c = json.loads((base / "broadcast-v45" / n / "camera.json").read_text())
    ix, _, _ = pitch_roles.select(x, f, "visibility")
    return d, base / "holdout-v45" / n, x, c, f, np.load(d / "features.npz")["z"], ix


def prepare():
    rows = []
    cards = []
    for d, p, x, c, f, z, ix in [*inputs(), fifth_input()]:
        n = d.name
        path = Path(manifest[n]["path"])
        assert sha(path) == manifest[n]["sha256"]
        ix = ix[np.load(path.parent / "guarded.npy")]
        x, f, z = x[ix], f[ix], z[ix]
        assert np.array_equal(x, np.load(path))
        _, idx, _ = match(labels(p, len(c)), x)
        hits = np.zeros(len(x), bool)
        hits[idx[idx >= 0]] = True
        dest = root / n
        dest.mkdir(exist_ok=True)
        np.savez(dest / "data.npz", x=x, f=f, z=z, hits=hits, g=geometry(x, f))
        (dest / "source.json").write_text(json.dumps([str(p), c]))
        tracks = sorted(group(x, 6).items(), key=lambda a: -len(a[1]))
        pure = sum(len(t) for k, t in tracks if not hits[t].any())
        print(n, len(x), sum(~hits), pure, flush=True)
        for k, t in tracks:
            if len(t) < 15:
                continue
            i = t[len(t) // 2]
            j, l, u, r, b = x[i, :5].astype(int)
            img = cv2.imread(str(p / f"{j + 1:06}.jpg"))
            crop = img[max(0, u - 3) : b + 3, max(0, l - 3) : r + 3]
            card = np.zeros((99, 48, 3), np.uint8)
            card[:74] = cv2.resize(crop, (48, 74))
            cv2.putText(card, str(len(rows)), (0, 86), 0, 0.41, (255, 255, 255))
            cv2.putText(
                card, str(len(t)) + "/" + str(sum(~hits[t])), (0, 97), 0, 0.32, (0, 220, 255)
            )
            rows.append([n, int(k), len(t), int(sum(~hits[t]))])
            cards.append(card)
    (root / "cards.json").write_text(json.dumps(rows))
    for j in range(0, len(cards), 200):
        a = cards[j : j + 200]
        a.extend([np.zeros_like(cards[0])] * (-len(a) % 20))
        cv2.imwrite(
            str(root / f"{j}.jpg"),
            np.vstack([np.hstack(a[k : k + 20]) for k in range(0, len(a), 20)]),
        )
    print(len(rows))


if __name__ == "__main__":
    prepare()
