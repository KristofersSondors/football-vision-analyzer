"""Short-gap offline ID recovery after switch-gap diagnosis, no new boxes."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import benchmark_tiny_overlap_tracking as trained
import numpy as np
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_player_motion_candidates import gates
from benchmark_spatial_player_tracking import input_batches

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.boxmot_memory import clean_person_flags
from football_vision.tracking.learned_reacquisition import recover_player_fragments
from football_vision.tracking.lookahead_verified import clean_view_flags
from football_vision.tracking.spatial_visibility import clear_crop_bands
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

ROOT = trained.ROOT
OUT = trained.training.OUT / "reacquisition"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    parent = trained.checked_plan()
    diagnosis = trained.training.OUT / "switch-cause-inspection-v2/detector-gap-inputs.json"
    if not diagnosis.is_file():
        raise ValueError("Verify the source-gap diagnosis before this separate recovery hypothesis")
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/learned_reacquisition.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
    ]:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": parent["sources"],
            "inputs": parent["inputs"],
            "models": parent["models"],
            "controls": parent["controls"],
            "parent_runtime_plan_sha256": sha256_file(trained.OUT / "locked-plan.json"),
            "gap_diagnosis_sha256": sha256_file(diagnosis),
            "source_sha256": hashes,
            "profiles": {
                str(gap): asdict(
                    TrackletLinkConfig(
                        maximum_gap_seconds=gap, maximum_prediction_error_heights=1.0
                    )
                )
                for gap in [1.0, 2.0]
            },
            "models_to_compare": ["motion-only", "original", "native-control", "quality-aware"],
            "endpoint_verification": {
                "minimum_similarity": 0.65,
                "minimum_margin": 0.08,
                "minimum_votes": 0.75,
            },
            "hypothesis": "After direct visual training fails, inspect returning fragments rather than frame-level edge penalties. Same unmodified causal measured outputs. Motion proposes mutual-best noncoexisting raw-ID aliases with dual-endpoint velocity, size and ambiguity guards; compare1s/2s maximum gap. Neural arms may only veto, require3 spaced incoming clean and returning supported query views, inspect at most24 endpoint frames/8views. Compare competing ended nearby identities for ambiguity. Original/native/quality neural controls share rules. No interpolation, hidden player boxes, roster identity or extra detections. Full offline identity aliases, not streaming or bounded-latency published-prefix guarantee.",
            "selection": "Each clip IDF1/HOTA nondecreasing, IDSW no increase, TP99/FP105 vs causal and same-gap original learned control. Quality also no worse than same-gap native. Trained candidate needs actual aliases and summedIDSW <=90% causal. Motion-only is diagnostic, not deployable candidate. Highest macroIDF1 passing then fewer switches then shorter gap. Only then prospective new-time confirmation; final118577 and old reserved windows never accessed.",
            "fresh_if_passes": parent["fresh_if_passes"],
            "limits": parent["limits"]
            + " New exposed-data recovery hypothesis, not a retuning of the completed failed online experiment. GT is only used after saving every proposed result. Global identity relabelling can rely on later measured endpoints across the clip, so no live UI promise is made.",
        },
    )


def checked_plan():
    trained.checked_plan()
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(trained.OUT / "locked-plan.json") != plan["parent_runtime_plan_sha256"]:
        raise ValueError("Shared runtime source changed")
    for path, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError("Recovery code changed after lock")
    return plan


def appearance_maps(name, plan, model, records):
    batches = input_batches(plan, name)
    vectors = trained.load_features(model, name, batches)
    admitted = {d.detection_id for d in records}
    reference, query = {}, {}
    size = (3840, 1906) if name.startswith("night") else (4096, 1080)
    for frame, batch in batches.items():
        clean = clean_view_flags(batch)
        partly = clean_person_flags(batch, minimum_height=20, maximum_ioa=0.5)
        boxes = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in batch], float
        ).reshape(-1, 4)
        bands = clear_crop_bands(boxes, image_size=size)
        for d, feature, ref, partial, clear in zip(
            batch, vectors[frame], clean, partly, bands, strict=True
        ):
            if d.detection_id not in admitted or d.role in {"referee", "staff"} or d.team_conflict:
                continue
            if ref:
                reference[d.detection_id] = feature
            if partial and clear.sum() >= 2 and d.bbox.width >= 6:
                query[d.detection_id] = feature
    return reference, query


def run_arm(records, profile, model, maps, plan):
    config = TrackletLinkConfig(**profile)
    if model == "motion-only":
        return link_player_tracklets(records, config)
    return recover_player_fragments(
        records,
        config,
        reference_features=maps[model][0],
        query_features=maps[model][1],
        **plan["endpoint_verification"],
    )


def screen(plan):
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    causal = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        records = read_rows(Path(plan["inputs"][name]["forward"]["path"]))
        maps = {model: appearance_maps(name, plan, model, records) for model in plan["models"]}
        predictions, audits = {}, {}
        for gap, profile in plan["profiles"].items():
            for model in plan["models_to_compare"]:
                arm = f"{model}-{gap}"
                predictions[arm], audits[arm] = run_arm(records, profile, model, maps, plan)
                if any(
                    replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id)
                    != before
                    for before, after in zip(records, predictions[arm], strict=True)
                ):
                    raise ValueError("Recovery altered a measured source field")
                (folder / (arm + ".jsonl")).write_text(
                    "".join(json.dumps(d.to_dict()) + "\n" for d in predictions[arm])
                )
                write_json(folder / (arm + "-audit.json"), audits[arm])
        frames = list(range(spec["start"], spec["stop"]))
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, rows in predictions.items():
            value = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            value["guards_vs_causal"] = gates(causal["clips"][name]["0"], value)
            value["accepted_links"] = len(
                audits[arm].get("accepted_links", audits[arm].get("links", []))
            )
            metrics[arm] = value
            print(
                "MEASURED ID RECOVERY",
                name,
                arm,
                {k: value[k] for k in ["IDF1", "HOTA", "IDSW", "accepted_links"]},
                flush=True,
            )
        for gap in plan["profiles"]:
            for model in ["native-control", "quality-aware"]:
                metrics[f"{model}-{gap}"]["guards_vs_original"] = gates(
                    metrics[f"original-{gap}"], metrics[f"{model}-{gap}"]
                )
                if model == "quality-aware":
                    metrics[f"{model}-{gap}"]["guards_vs_native"] = gates(
                        metrics[f"native-control-{gap}"], metrics[f"{model}-{gap}"]
                    )
        report["clips"][name] = metrics
    aggregate, passing = {}, []
    for arm in next(iter(report["clips"].values())):
        values = [r[arm] for r in report["clips"].values()]
        aggregate[arm] = {
            "macro_IDF1": float(np.mean([v["IDF1"] for v in values])),
            "sum_IDSW": sum(v["IDSW"] for v in values),
        }
        safe = all(
            all(guard.values())
            for value in values
            for key, guard in value.items()
            if key.startswith("guards_")
        )
        if (
            arm.startswith(("native-control", "quality-aware"))
            and safe
            and aggregate[arm]["sum_IDSW"] <= 0.9 * causal["aggregate"]["0"]["sum_IDSW"]
            and sum(v["accepted_links"] for v in values) > 0
        ):
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing,
            key=lambda a: (
                aggregate[a]["macro_IDF1"],
                -aggregate[a]["sum_IDSW"],
                a.endswith("1.0"),
            ),
            default=None,
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("RECOVERY CANDIDATE FOR NEW TIME", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen"])
    prepare() if parser.parse_args().stage == "prepare" else screen(checked_plan())
