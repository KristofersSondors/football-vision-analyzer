"""Frozen offline ID-only comparison; never train or consume truth during linking."""

import argparse
import json
import shutil
import time
from pathlib import Path

from benchmark_native_player_details import truth_for
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as ONLINE
from improve_player_continuity import guards
from improve_player_continuity import plan as online_plan

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.fragment_assignment import assign_player_fragments
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

OUT = ONLINE / "offline-fragment-v1"


def prepare():
    parent = online_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/fragment_assignment.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "online_plan_sha256": sha256_file(ONLINE / "locked-plan.json"),
            "source_sha256": hashes,
            "methods": ["whole-id-control", "fragment-global"],
            "profiles": parent["offline_profiles"],
            "jump_heights": 0.75,
            "online_profiles": list(parent["profiles"]),
            "selection": parent["selection"],
            "limits": "All 8 predetermined online arms, 2 gap bounds, 2 offline methods reported. Global fragment-local aliases use future observations. Original continuity edges are available, not mandatory. No rows, scores, boxes or timestamps altered; no truth input to linking. Both development clips exposed; final118577 and other reserved windows unopened. No automatic promotion.",
        },
    )


def plan():
    parent = online_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(ONLINE / "locked-plan.json") != record["online_plan_sha256"]:
        raise ValueError("Online source protocol changed")
    for relative, expected in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Offline implementation changed after lock")
    return record, parent


def screen(*, weak):
    record, parent = plan()
    input_folder = ONLINE / ("weak-screen" if weak else "high-screen")
    controls = json.loads((input_folder / "comparison.json").read_text())
    destination = OUT / ("weak-screen" if weak else "high-screen")
    destination.mkdir(exist_ok=True)
    report = {}
    for match, arms in controls["sequences"].items():
        report[match] = {}
        truth = None
        for arm, control in arms.items():
            input_path = input_folder / match / f"{arm}.jsonl"
            checksum = sha256_file(input_path)
            if checksum != control["tracked_sha256"]:
                raise ValueError("Measured online source changed")
            with input_path.open(encoding="utf-8") as stream:
                rows = [Detection.from_dict(json.loads(line)) for line in stream]
            frames = list(range(parent["frames"]))
            if truth is None:
                truth = truth_for(parent["sources"][match]["labels"], frames)
            for gap, config in record["profiles"].items():
                for method in record["methods"]:
                    name = f"{arm}--{method}--{gap}s"
                    folder = destination / match / name
                    folder.mkdir(parents=True, exist_ok=True)
                    receipt = folder / "result.json"
                    predictions = folder / "predictions.jsonl"
                    if receipt.exists():
                        result = json.loads(receipt.read_text())
                        if (
                            result["input_sha256"] != checksum
                            or sha256_file(predictions) != result["predictions_sha256"]
                        ):
                            raise ValueError("Completed offline result changed")
                        report[match][name] = result
                        continue
                    if predictions.exists():
                        raise ValueError("Partial offline output retained for inspection")
                    started = time.perf_counter()
                    function = (
                        link_player_tracklets
                        if method == "whole-id-control"
                        else assign_player_fragments
                    )
                    kwargs = (
                        {}
                        if method == "whole-id-control"
                        else {"jump_heights": record["jump_heights"]}
                    )
                    output, audit = function(rows, TrackletLinkConfig(**config), **kwargs)
                    seconds = time.perf_counter() - started
                    with predictions.open("x", encoding="utf-8") as stream:
                        for row in output:
                            stream.write(json.dumps(row.to_dict()) + "\n")
                    write(folder / "audit.json", audit)
                    metrics = evaluate_identities(
                        output,
                        truth,
                        frames,
                        trackeval_root=ROOT / "outputs/dependencies/TrackEval",
                    )
                    # ID-only recovery must preserve exact measured coverage and false positives.
                    for key in ["CLR_TP", "CLR_FP", "CLR_FN"]:
                        if metrics[key] != control["metrics"][key]:
                            raise ValueError("ID recovery changed detector coverage")
                    result = {
                        "input_sha256": checksum,
                        "predictions_sha256": sha256_file(predictions),
                        "metrics": metrics,
                        "guards": guards(metrics, parent["inputs"][match]["controls"]),
                        "association_seconds": seconds,
                        "offline_future_observations": True,
                        "cross_id_links": audit.get("cross_id_links", len(audit.get("links", []))),
                    }
                    write(receipt, result)
                    report[match][name] = result
                    print(
                        "OFFLINE METRICS",
                        match,
                        name,
                        {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                        flush=True,
                    )
    write(
        destination / "comparison.json",
        {"sequences": report, "default_changed": False},
        exclusive=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "high", "weak"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        screen(weak=stage == "weak")
