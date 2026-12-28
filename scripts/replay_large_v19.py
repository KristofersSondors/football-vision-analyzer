"""Replay the frozen v16 pipeline on a new detector, without using test labels."""

import json
import sys

import cv2
import evaluate_hard_player_detector as hard
import numpy as np
import torch
from benchmark_player_runtime_memory import prepare_observations
from evaluate_expanded_players import configuration
from infer_large_v19 import BASE, CLIPS, OUT, ROOT, STARTS, WEIGHT, sha
from prepare_observed_gap_trial import matrix
from train_sports_player_identity import backend_for

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import (
    crossing_repair,
    edge_refinement,
    football_reid,
    gap_assignment,
    global_paths,
    line_refinement,
    local_repair,
    panorama_link,
    pitch_memory,
    player_rescue,
    recovery_evidence,
    recurring_scene,
    sports_link,
    temporal_reid,
)
from football_vision.tracking import observed_gap_trial as repair
from football_vision.tracking.observed_gap_trial import group


def read(p):
    return json.loads(p.read_text())


RAW_DIR = OUT


def first(m, threshold=0.35):
    raw = {f: [] for f in range(3000)}
    digest = sha(WEIGHT)
    for start in STARTS:
        with np.load(RAW_DIR / f"{m}-{start}.npz") as cache:
            assert cache["weight"].item() == digest and np.array_equal(
                cache["frames"], np.arange(start, start + 100)
            )
            for n, (f, l, t, r, b, conf, tile) in enumerate(cache["rows"]):
                f = int(f)
                assert start <= f < start + 100 and conf >= 0.099
                source = f"tile{int(tile) - 1:02d}-" if tile else ""
                prefix = "weak-" if conf < 0.35 else ""
                raw[f].append(
                    Detection(
                        f"{prefix}f{f:08d}-{source}d{n:06d}",
                        f,
                        f / 25,
                        "player",
                        float(conf),
                        BoundingBox(l, t, r, b),
                        source_class_id=0,
                    )
                )
    p = read(ROOT / "camera-scale-player-training-20261113-v1/locked-plan.json")
    old = read(ROOT / "focused-player-detector-v1/evaluation-plan.json")
    config = configuration(m, candidate=read(BASE / "candidate.json"))
    field = (
        PitchRegionFilter(config.field_filter, width=4096, height=1080)
        if config.field_filter.enabled
        else None
    )
    batches = {
        t: prepare_observations(
            sorted(v, key=lambda d: d.confidence < 0.35), config, field_filter=field
        )
        for t, v in raw.items()
    }
    active = hard.field_filter(m, config, p, old)
    accepted = matrix(r for v in batches.values() for r in active.partition(v)[0])
    arms, _ = hard.pipeline(m, batches, config, p, old, threshold=threshold)
    final = matrix(arms["complete-pipeline"])
    raw_rows = matrix(r for v in raw.values() for r in v)
    np.savez(
        OUT / f"{m}-initial.npz",
        raw=raw_rows,
        field=accepted,
        final=final,
        single=matrix(arms["single-detector"]),
        weight=digest,
    )
    return final, raw_rows, accepted


def refine(m, final, raw, field, colors, get_evidence):
    b = final[final[:, 6] >= 0]
    linked, _ = repair.reconnect(b, colors)
    c, _ = repair.recover(linked, field, raw, True, True)
    feat = get_evidence(c)
    four, _ = recovery_evidence.refine(c, feat, recovery_evidence.prepare(c, b, feat))
    lookup = {tuple(r[:6]): v for r, v in zip(c, feat)}
    aligned = np.array([lookup[tuple(r[:6])] for r in four])
    mask = recurring_scene.recurring_scene(four, aligned[:, 0])
    control, _ = player_rescue.reidentify(four[~mask], aligned[~mask])
    return control, aligned[~mask]


def link(m, control, aligned, data, bank):
    features = dict(zip(data["idx"], data["vec"]))
    position, ensemble, _ = panorama_link.calibrate(m, control)
    memory = pitch_memory.gallery(control, bank, features)
    _, stats = sports_link.link(control, features)
    extras = (
        panorama_link.mutual_history(control, memory, stats["pairs"])
        + sports_link.link(control)[1]["pairs"]
    )
    rows, _ = panorama_link.reconcile(
        control, features, memory, stats["pairs"], extras, position, ensemble
    )
    rows, _ = panorama_link.bridge(rows, aligned)
    position, ensemble, _ = line_refinement.calibrate(m, rows)
    rows, _ = line_refinement.contained(rows, aligned, position, ensemble)
    position, ensemble, _ = edge_refinement.calibrate(m, rows)
    rows, _ = edge_refinement.short_returns(rows, aligned, position, ensemble)
    rows, _ = edge_refinement.vacancy(rows, aligned)
    rows, _ = global_paths.optimize(rows, aligned, "crowd", 0.15)
    rows, _ = gap_assignment.continuous(rows, aligned, moving=True)
    return rows


def finish(rows, aligned, data):
    model_path = ROOT / "football-reid-v12/football-projection.npy"
    assert sha(model_path) == read(model_path.parent / "training.json")["sha256"]
    features = dict(zip(data["idx"], data["vec"]))
    z = football_reid.project(data["vec"], np.load(model_path))
    prior = football_reid.connect(rows, aligned, features, "active")[0]
    learned = football_reid.connect(rows, aligned, dict(zip(data["idx"], z)), "active")[0]
    rows, _ = football_reid.incremental(rows, learned, prior)
    path = ROOT / "football-reid-v14/temporal.pt"
    assert sha(path) == read(path.parent / "training.json")["sha256"]
    model = temporal_reid.Temporal()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    rows = temporal_reid.predict(rows, data["idx"], data["vec"], model)["guarded"][0]
    rows, _ = local_repair.apply_repairs(rows, local_repair.propose(rows), 0.2)
    proposals = crossing_repair.candidates(rows, aligned, features)
    return crossing_repair.exchange(rows, proposals, "direction")[0]


def verify(m):
    old = ROOT / "observed-gap-20261216"
    d = np.load(old / f"{m}-base.npz")

    def evidence(c):
        assert np.array_equal(c, np.load(old / f"{m}-combined-pred.npy"))
        return np.load(ROOT / "recovery-evidence-v1" / f"{m}-features.npy")

    x, colors = refine(
        m, d["final"], d["raw"], d["field"], np.load(old / f"{m}-colors.npy"), evidence
    )
    assert np.array_equal(x, np.load(ROOT / "player-rescue-v1" / f"{m}-reid-pred.npy"))
    print(m, "recovery exact", flush=True)
    rows = link(
        m,
        x,
        colors,
        np.load(ROOT / "tracklet-sports-v1" / f"{m}-sports.npz"),
        np.load(ROOT / "pitch-memory-v1" / f"{m}-sports.npz"),
    )
    assert np.array_equal(rows, np.load(ROOT / "gap-assignment-v1" / f"{m}-moving-pred.npy"))
    print(m, "links exact", flush=True)
    x = finish(rows, colors, np.load(ROOT / "football-reid-v12" / f"{m}-features.npz"))
    baseline = ROOT / "crossing-repair-v16"
    path = baseline / f"{m}-direction-pred.npy"
    assert sha(path) == read(baseline / "selected-baseline.json")["clips"][m]["sha256"]
    assert np.array_equal(x, np.load(path))
    print(m, "v16 exact", flush=True)


def torso(a, path):
    colors = np.zeros((len(a), 3))
    cap = cv2.VideoCapture(path)
    try:
        for f in range(3000):
            ok, img = cap.read()
            if not ok:
                raise RuntimeError("Missing development frame")
            for i in np.flatnonzero(a[:, 0] == f):
                x, y, r, b = a[i, 1:5]
                h = b - y
                dx = r - x
                patch = img[
                    round(y + 0.19 * h) : round(y + 0.48 * h),
                    round(x + 0.27 * dx) : round(x + 0.73 * dx),
                ]
                if patch.size:
                    colors[i] = np.median(patch.reshape(-1, 3), 0)
    finally:
        cap.release()

    return colors


def evidence(rows, path, m):
    frames = group(rows, 0)
    cap = cv2.VideoCapture(path)
    samples = []
    for f in range(0, 3000, 100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise ValueError(f)
        samples.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cap.release()
    background = np.median(np.array(samples), axis=0).astype(np.uint8)
    del samples
    print(m, "background ready", flush=True)
    cap = cv2.VideoCapture(path)
    evidence = np.zeros((len(rows), 10))
    for f in range(3000):
        ok, img = cap.read()
        if not ok:
            raise ValueError(f)
        for i in frames.get(f, []):
            x, y, r, b = np.rint(rows[i, 1:5] * 0.5).astype(int)
            x = max(0, x)
            y = max(0, y)
            patch = img[2 * y : 2 * b, 2 * x : 2 * r]
            bg = background[y:b, x:r]
            if not bg.size or not patch.size:
                continue
            patch = cv2.resize(patch, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)
            delta = cv2.absdiff(patch, bg).max(axis=2)
            h, w = delta.shape
            sel = np.s_[int(0.14 * h) : int(0.81 * h), int(0.24 * w) : max(1, int(0.76 * w))]
            if not delta[sel].size:
                continue
            evidence[i, 0] = np.mean(delta[sel] > 25)
            for j, (top, bottom) in enumerate(((0.18, 0.45), (0.45, 0.65), (0.65, 0.88))):
                region = np.s_[
                    int(top * h) : max(int(top * h) + 1, int(bottom * h)),
                    int(0.25 * w) : max(1, int(0.75 * w)),
                ]
                pixels = patch[region].reshape(-1, 3)
                mask = delta[region].ravel() > 20
                if mask.sum() >= 3:
                    pixels = pixels[mask]
                if len(pixels):
                    evidence[i, 1 + 3 * j : 4 + 3 * j] = np.median(pixels, axis=0)
        if f % 500 == 0:
            print(m, f, flush=True)
    cap.release()

    return evidence


def descriptors(rows, path, model, m):
    keep = set(np.flatnonzero(rows[:, 0] % 5 == 0))
    for ix in group(rows, 6).values():
        keep.update(ix[:6] + ix[-6:])
        for k in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            keep.update(ix[max(0, k - 1) : k + 3])
    idx = np.array(sorted(keep))
    frames = group(rows[idx], 0)
    vec = np.empty((len(idx), 512), np.float32)
    cap = cv2.VideoCapture(path)
    print(m, len(idx), flush=True)
    try:
        pending = []
        indexes = []
        with torch.inference_mode():
            for f in range(3000):
                if not cap.grab():
                    raise ValueError(f)
                if f in frames:
                    ok, img = cap.retrieve()
                    if not ok:
                        raise ValueError(f)
                    ids = frames[f]
                    pending.append(model.get_crops(rows[idx[ids], 1:5].astype(np.float32), img))
                    indexes.extend(ids)
                if len(indexes) >= 96 or (indexes and f == 2999):
                    z = model.model(torch.cat(pending))
                    vec[indexes] = torch.nn.functional.normalize(z, dim=1).cpu().numpy()
                    pending.clear()
                    indexes.clear()
                if f % 500 == 0:
                    print(m, f, flush=True)
    finally:
        cap.release()
    assert np.isfinite(vec).all() and np.allclose(np.linalg.norm(vec, axis=1), 1, atol=0.001)

    return {"idx": idx, "vec": vec}


def sports(rows, path, model):
    ends = np.array(
        sorted({i for ix in group(rows, 6).values() if len(ix) >= 5 for i in ix[:12] + ix[-12:]})
    )
    memory = np.flatnonzero((rows[:, 0] % 25 == 0) & (rows[:, 5] >= 0.5))
    banks = [{"idx": ix, "vec": np.zeros((len(ix), 512), np.float32)} for ix in (ends, memory)]
    frames = [group(rows[ix], 0) for ix in (ends, memory)]
    cap = cv2.VideoCapture(path)
    try:
        for f in range(3000):
            if not cap.grab():
                raise RuntimeError(f)
            if all(f not in table for table in frames):
                continue
            ok, img = cap.retrieve()
            assert ok
            for bank, table in zip(banks, frames):
                if f not in table:
                    continue
                ix = table[f]
                with torch.inference_mode():
                    bank["vec"][ix] = model.get_features(
                        rows[bank["idx"][ix], 1:5].astype(np.float32), img
                    )
    finally:
        cap.release()
    for bank in banks:
        assert np.isfinite(bank["vec"]).all() and (np.linalg.norm(bank["vec"], axis=1) > 0).all()
    return banks


def run(m, *, prepare_only=False, threshold=0.35):
    if (threshold, OUT) not in ((0.35, RAW_DIR), (0.4, RAW_DIR / "threshold40")):
        raise ValueError("isolated output required")
    if m not in CLIPS:
        raise ValueError(m)
    path = read(BASE / "locked-plan.json")["sources"][m]["video"]
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    digest = sha(WEIGHT)

    def cache(name, compute):
        target = OUT / f"{m}-{name}.npz"
        if target.exists():
            with np.load(target) as saved:
                assert saved["weight"].item() == digest
                return {k: saved[k] for k in saved.files if k != "weight"}
        value = compute()
        np.savez(target, weight=digest, **value)
        return value

    def initial():
        if not (OUT / f"{m}-initial.npz").exists():
            first(m, threshold)
        with np.load(OUT / f"{m}-initial.npz") as src:
            assert src["weight"].item() == digest
            raw, field, final = src["raw"], src["field"], src["final"]
        print("initial", m, len(final), flush=True)
        measured = final[final[:, 6] >= 0]
        colors = torso(measured, path)
        x, aligned = refine(m, final, raw, field, colors, lambda c: evidence(c, path, m))
        return {"rows": x, "colors": aligned}

    inputs = cache("refined", initial)
    if prepare_only:
        return
    control, aligned = inputs["rows"], inputs["colors"]
    model = backend_for(read(ROOT / "sportsreid-three-match-training-v1/locked-plan.json"))

    def association():
        data, bank = sports(control, path, model)
        print("sports", m, len(control), flush=True)
        return {"rows": link(m, control, aligned, data, bank)}

    rows = cache("linked", association)["rows"]
    desc = cache("descriptors", lambda: descriptors(rows, path, model, m))
    final = finish(rows, aligned, desc)
    assert np.array_equal(final[:, :6], control[:, :6])
    assert len(set(zip(final[:, 0], final[:, 6]))) == len(final)
    np.save(OUT / f"{m}-direction-pred.npy", final)
    print("finished", m, len(final), flush=True)


if __name__ == "__main__":
    for m in CLIPS:
        if sys.argv[1:] == ["verify"]:
            verify(m)
        elif not sys.argv[1:] or m in sys.argv[1:]:
            run(m)
