"""Post-global-ReID follow-up: constrain weak geometry, preserve strong ByteTrack matches."""

import argparse
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_sportsreid_players import OUT as SPORTS
from benchmark_sportsreid_players import ROOT, load_features
from benchmark_sportsreid_players import check_plan as check_sports

from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.bytetrack_contrastive import (
    ContrastiveByteTrack,
    ContrastiveGateConfig,
)

OUT = SPORTS.parent / "contrastive-bytetrack-v1"


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    original = check_sports()
    OUT.mkdir(exist_ok=False)
    plan = {
        "sources": original["sources"],
        "inputs": original["inputs"],
        "models": original["models"],
        "controls": original["controls"],
        "arms": {
            f"{encoder}-{mode}": {
                "encoder": encoder,
                "gate": asdict(ContrastiveGateConfig(mode=mode)),
            }
            for encoder in ["generic", "sports"]
            for mode in ["veto", "rank"]
        },
        "sports_plan_sha256": sha256_file(SPORTS / "locked-plan.json"),
        "hypothesis": "Development follow-up after global sports BoT-SORT still increased switches. "
        "Same detector, field filter, ByteTrack lifecycle and IoU admission. Only reduce already "
        "feasible weak IoU edges (<.5), never boost/revive edges or alter strong geometry. Require "
        "two competing clean recent predicted identities, >=3 spaced views each, explicit relative "
        "appearance evidence. Keep geometry unchanged when evidence is weak/missing/ambiguous. "
        "Two fixed gate modes, two descriptors, no retuning after scoring these arms.",
        "selection": "Each clip IDF1/HOTA nondecreasing, switches no worse, TP>=99%, FP<=105% vs causal. "
        "Sports also no worse than same-gate generic. Require modified edges and either macro IDF1 "
        "gain>=.01 or summed IDSW<=90% vs causal. Highest macro IDF1 passing, then veto. "
        "Then both prospective time checks, no automatic global default change.",
        "fresh_if_passes": original["fresh_if_passes"],
        "limits": "Source predicted banks can be contaminated; clean geometry is not visibility truth. "
        "Development follow-up, not new independent test data. No model training or ball changes. "
        "Final118577 and old reserved windows untouched. Public author weights research-only pending "
        "deployment review; no claim of flawless/off-camera tracking.",
        "source_sha256": {},
    }
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/bytetrack_contrastive.py",
        ROOT / "src/football_vision/tracking/bytetrack.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        plan["source_sha256"][relative.as_posix()] = sha256_file(path)
    write_json(OUT / "locked-plan.json", plan)


def check_plan():
    check_sports()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(SPORTS / "locked-plan.json") != plan["sports_plan_sha256"]:
        raise ValueError("Descriptor experiment changed")
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Contrastive gate changed after lock")
    return plan


def run_arm(name, spec, batches, features, settings):
    config = load_config(ROOT / spec["config"])
    dimensions = (3840, 1906) if name.startswith("night") else (4096, 1080)
    tracker = ContrastiveByteTrack(
        config.tracking,
        frame_rate=25,
        image_size=dimensions,
        gate=ContrastiveGateConfig(**settings["gate"]),
    )
    result = []
    started = time.perf_counter()
    for frame, batch in batches.items():
        output = tracker.update(batch, timestamp_seconds=frame / 25, embeddings=features[frame])
        sources = {d.detection_id: d for d in batch}
        if any(
            replace(d, track_id=sources[d.detection_id].track_id) != sources[d.detection_id]
            for d in output
        ):
            raise ValueError("Gate altered a measured source field")
        result.extend(output)
    return result, {
        "modified_edges": tracker.modified_edges,
        "visual_matrix_calls": tracker.visual_matrix_calls,
        "clean_updates": tracker.clean_updates,
        "association_seconds": time.perf_counter() - started,
        "neural_time_included": False,
    }


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    control = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
        features = {e: load_features(e, name, batches) for e in plan["models"]}
        # Off mode must reproduce the exact selected causal source before testing gates.
        off = {"encoder": "generic", "gate": asdict(ContrastiveGateConfig(mode="off"))}
        baseline, _ = run_arm(name, spec, batches, features["generic"], off)
        if baseline != read_rows(Path(plan["inputs"][name]["forward"]["path"])):
            raise ValueError("Off gate changed the causal tracker")
        predictions, audits = {}, {}
        for arm, settings in plan["arms"].items():
            predictions[arm], audits[arm] = run_arm(
                name, spec, batches, features[settings["encoder"]], settings
            )
            (folder / f"{arm}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in predictions[arm])
            )
            write_json(folder / f"{arm}-audit.json", audits[arm])
        frames = list(range(spec["start"], spec["stop"]))
        truth, metrics = truth_for(spec["labels"], frames), {}
        for arm, result in predictions.items():
            value = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value.update(guards_vs_causal=gates(control["clips"][name]["0"], value), **audits[arm])
            metrics[arm] = value
            print(
                name,
                arm,
                {
                    k: value[k]
                    for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP", "modified_edges"]
                },
                flush=True,
            )
        for mode in ["veto", "rank"]:
            metrics[f"sports-{mode}"]["guards_vs_generic"] = gates(
                metrics[f"generic-{mode}"], metrics[f"sports-{mode}"]
            )
        report["clips"][name] = metrics
    aggregate, passing = {}, []
    for arm in plan["arms"]:
        values = [c[arm] for c in report["clips"].values()]
        aggregate[arm] = {
            "macro_mean_IDF1": sum(v["IDF1"] for v in values) / len(values),
            "sum_IDSW": sum(v["IDSW"] for v in values),
        }
        safe = all(all(v["guards_vs_causal"].values()) for v in values)
        if arm.startswith("sports"):
            safe = safe and all(all(v["guards_vs_generic"].values()) for v in values)
        meaningful = (
            aggregate[arm]["macro_mean_IDF1"] >= control["aggregate"]["0"]["macro_mean_IDF1"] + 0.01
            or aggregate[arm]["sum_IDSW"] <= 0.9 * control["aggregate"]["0"]["sum_IDSW"]
        )
        if safe and meaningful and sum(v["modified_edges"] for v in values) > 0:
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing,
            key=lambda a: (aggregate[a]["macro_mean_IDF1"], a.endswith("veto")),
            default=None,
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("SELECTED", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else screen(check_plan())
