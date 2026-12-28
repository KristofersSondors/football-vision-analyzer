"""Frozen clean-view verification experiment on continuous measured player observations."""

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_long_player_lookahead import OUT as LONG
from benchmark_long_player_lookahead import ROOT, locked_plan
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates
from run_player_reid_head_pilot import WEIGHTS, load_backend

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    clean_view_flags,
    resolve_verified_lookahead,
)

OUT = LONG.parent / "verified-player-lookahead-v1"


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    original = locked_plan()
    OUT.mkdir(exist_ok=False)
    plan = {
        "sources": original["sources"],
        "horizons": [1, 2, 3, 5, 10],
        "motion": original["arms"]["10"],
        "arms": {
            "verified-moderate": asdict(
                ViewVerificationConfig(
                    minimum_similarity=0.50, minimum_margin=0.02, minimum_vote_fraction=2 / 3
                )
            ),
            "verified-conservative": asdict(ViewVerificationConfig()),
        },
        "weights": str(WEIGHTS),
        "weights_sha256": sha256_file(WEIGHTS),
        "inputs": {},
        "controls": {},
        "hypothesis": "Only motion-accepted corrections are eligible. Every changed source-ID segment, "
        "including transient mid-window swaps, needs at least three spaced clean views matching recent "
        "incoming identity views with a margin against its encounter partner. No new motion paths, "
        "global appearance costs, GT galleries, missing boxes or score changes. No threshold retuning.",
        "quality": {
            "minimum_confidence": 0.35,
            "minimum_height": 28,
            "minimum_width": 6,
            "maximum_other_person_ioa": 0.15,
            "fully_inside_original_image": True,
        },
        "selection": "Each clip: IDF1/HOTA nondecreasing, IDSW no increase, TP>=99%, FP<=105% "
        "vs both causal and adaptive controls. Require exercised view checks and actual corrections, "
        "plus macro IDF1 gain>=.01 or summed IDSW<=90% vs causal. Highest macro IDF1 passing, "
        "tie conservative. Then prospective day4000-4749 confirmation, no automatic deployment.",
        "fresh_if_passes": {"source": "day-3250-3999", "start": 4000, "stop": 4750},
        "limits": "Two exposed development extensions, not unseen games. No neural training, "
        "ball/label/split/default changes. Final118577 and older reserved time windows untouched. "
        "Geometry is not visibility truth. Same-kit generic OSNet and contaminated incoming "
        "source histories can fail. Optional local BoxMOT encoder is AGPL research integration.",
    }
    for name in plan["sources"]:
        path = LONG / "inputs" / name / "forward.jsonl"
        plan["inputs"][name] = {"path": str(path), "sha256": sha256_file(path)}
    for name, path in {
        "fixed": LONG / "screen/comparison.json",
        "adaptive": LONG / "adaptive/screen/comparison.json",
    }.items():
        plan["controls"][name] = {"path": str(path), "sha256": sha256_file(path)}
    files = [
        Path(__file__),
        ROOT / "src/football_vision/tracking/lookahead_verified.py",
        ROOT / "src/football_vision/tracking/lookahead_fragments.py",
        ROOT / "src/football_vision/tracking/lookahead.py",
        ROOT / "src/football_vision/tracking/boxmot_memory.py",
        ROOT / "scripts/run_player_reid_head_pilot.py",
    ]
    plan["source_sha256"] = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        plan["source_sha256"][relative.as_posix()] = sha256_file(path)
    write_json(OUT / "locked-plan.json", plan)


def check_plan():
    locked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Verified protocol code changed after lock")
    for receipt in [*plan["inputs"].values(), *plan["controls"].values()]:
        if sha256_file(Path(receipt["path"])) != receipt["sha256"]:
            raise ValueError("Frozen input/control changed")
    if sha256_file(WEIGHTS) != plan["weights_sha256"]:
        raise ValueError("Descriptor checkpoint changed")
    return plan


def acquire(plan):
    folder = OUT / "features"
    folder.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    backend = load_backend()
    for name, spec in plan["sources"].items():
        rows = read_rows(Path(plan["inputs"][name]["path"]))
        grouped = {f: [] for f in range(spec["start"], spec["stop"])}
        for row in rows:
            grouped[row.frame_index].append(row)
        capture = cv2.VideoCapture(spec["video"])
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Unexpected source timing")
        width, height = int(capture.get(3)), int(capture.get(4))
        capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
        ids, features, lineage = [], [], []
        started = time.perf_counter()
        try:
            for frame, batch in grouped.items():
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Missing/misaligned original source frame")
                selected = [
                    d
                    for d, flag in zip(batch, clean_view_flags(batch), strict=True)
                    if flag
                    and d.track_id is not None
                    and d.bbox.x1 >= 0
                    and d.bbox.y1 >= 0
                    and d.bbox.x2 <= width
                    and d.bbox.y2 <= height
                ]
                boxes = np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in selected], np.float32
                ).reshape(-1, 4)
                vectors = backend.get_features(boxes, image) if selected else np.empty((0, 512))
                if vectors.shape != (len(selected), 512) or not np.isfinite(vectors).all():
                    raise ValueError("Unexpected clean descriptor shape/content")
                if len(vectors) and (np.linalg.norm(vectors, axis=1) < 1e-12).any():
                    raise ValueError("Zero clean descriptor")
                ids.extend(d.detection_id for d in selected)
                features.extend(vectors)
                lineage.extend(
                    {
                        "detection_id": d.detection_id,
                        "frame": frame,
                        "bbox_xyxy": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                    }
                    for d in selected
                )
                if (frame - spec["start"]) % 150 == 0:
                    print(name, "clean views", frame - spec["start"], "/750", flush=True)
        finally:
            capture.release()
        np.savez_compressed(
            folder / f"{name}.npz",
            ids=np.asarray(ids),
            vectors=np.asarray(features, dtype=np.float32).reshape(-1, 512),
        )
        write_json(folder / f"{name}-lineage.json", lineage)
        write_json(
            folder / f"{name}-manifest.json",
            {
                "features_sha256": sha256_file(folder / f"{name}.npz"),
                "lineage_sha256": sha256_file(folder / f"{name}-lineage.json"),
                "source_observations_sha256": plan["inputs"][name]["sha256"],
                "source_video_sha256": spec["video_sha256"],
                "weights_sha256": plan["weights_sha256"],
                "observations": len(ids),
                "preparation_seconds": time.perf_counter() - started,
                "ground_truth_used_for_cropping": False,
            },
        )


def load_features(name):
    folder = OUT / "features"
    manifest = json.loads((folder / f"{name}-manifest.json").read_text())
    for filename, key in [
        (f"{name}.npz", "features_sha256"),
        (f"{name}-lineage.json", "lineage_sha256"),
    ]:
        if sha256_file(folder / filename) != manifest[key]:
            raise ValueError("Clean view cache changed")
    with np.load(folder / f"{name}.npz", allow_pickle=False) as cache:
        if len(set(cache["ids"].tolist())) != len(cache["ids"]):
            raise ValueError("Repeated clean descriptor ID")
        return dict(zip(cache["ids"].tolist(), cache["vectors"].copy(), strict=True))


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    fixed = json.loads(Path(plan["controls"]["fixed"]["path"]).read_text())
    adaptive = json.loads(Path(plan["controls"]["adaptive"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        rows = read_rows(Path(plan["inputs"][name]["path"]))
        features, frames = load_features(name), list(range(spec["start"], spec["stop"]))
        predictions, audits = {}, {}
        folder = target / name
        folder.mkdir()
        for arm, settings in plan["arms"].items():
            started = time.perf_counter()
            result, audit = resolve_verified_lookahead(
                rows,
                frames=frames,
                frame_rate=25,
                config=LookaheadConfig(**plan["motion"]),
                clean_features=features,
                verification=ViewVerificationConfig(**settings),
                horizons=tuple(plan["horizons"]),
            )
            audit["resolver_seconds"] = time.perf_counter() - started
            (folder / f"{arm}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in result)
            )
            write_json(folder / f"{arm}-audit.json", audit)
            predictions[arm], audits[arm] = result, audit
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, result in predictions.items():
            value = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            audit = audits[arm]
            views = [
                a["view_verification"]
                for e in audit["events"]
                for a in e["attempts"]
                if "view_verification" in a
            ]
            value.update(
                changed_observations=audit["changed_observations"],
                accepted_encounters=sum(e["accepted"] for e in audit["events"]),
                view_checks=len(views),
                view_vetoes=sum(not v["accepted"] for v in views),
                view_reasons=dict(Counter(v["reason"] for v in views)),
                guards_vs_causal=gates(fixed["clips"][name]["0"], value),
                guards_vs_adaptive=gates(adaptive["clips"][name], value),
            )
            metrics[arm] = value
            print(
                name,
                arm,
                {
                    k: value[k]
                    for k in [
                        "IDF1",
                        "HOTA",
                        "IDSW",
                        "view_checks",
                        "view_vetoes",
                        "accepted_encounters",
                    ]
                },
                flush=True,
            )
        report["clips"][name] = metrics
    aggregate, passing = {}, []
    for arm in plan["arms"]:
        values = [c[arm] for c in report["clips"].values()]
        aggregate[arm] = {
            "macro_mean_IDF1": sum(m["IDF1"] for m in values) / len(values),
            "sum_IDSW": sum(m["IDSW"] for m in values),
        }
        safe = all(
            all(m[g].values()) for m in values for g in ["guards_vs_causal", "guards_vs_adaptive"]
        )
        meaningful = (
            aggregate[arm]["macro_mean_IDF1"] >= fixed["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * fixed["aggregate"]["0"]["sum_IDSW"]
        )
        if (
            safe
            and meaningful
            and any(m["view_checks"] and m["changed_observations"] for m in values)
        ):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing,
            key=lambda a: (aggregate[a]["macro_mean_IDF1"], a == "verified-conservative"),
            default=None,
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("SELECTED", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        plan = check_plan()
        acquire(plan) if stage == "acquire" else screen(plan)
