"""Fixed motion-method controls on identical strong/weak trained-detector observations."""

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

from benchmark_native_player_details import truth_for
from expanded_player_detector import ROOT, write
from improve_player_continuity import OUT as PARENT
from improve_player_continuity import guards, source_batches
from improve_player_continuity import plan as parent_plan

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.motion_candidates import MotionCandidateTracker

OUT = PARENT / "motion-method-controls-v1"


def prepare():
    parent_plan()
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/motion_candidates.py",
        ROOT / "src/football_vision/tracking/association.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "parent_sha256": sha256_file(PARENT / "locked-plan.json"),
            "source_sha256": hashes,
            "profiles": {
                "ocsort-default": {"method": "ocsort", "tracking": {}},
                "ocsort-tight-long": {
                    "method": "ocsort",
                    "tracking": {
                        "minimum_iou_threshold": 0.2,
                        "state_representation": "xcycwh",
                        "lost_track_buffer": 75,
                    },
                },
                "cbiou-unbuffered-long": {
                    "method": "cbiou",
                    "tracking": {
                        "minimum_iou_threshold": 0.2,
                        "state_representation": "xcycwh",
                        "lost_track_buffer": 75,
                    },
                    "buffer_first": 0.0,
                    "buffer_second": 0.0,
                    "gated_assignment": True,
                },
                "cbiou-buffered-recent-long": {
                    "method": "cbiou",
                    "tracking": {
                        "minimum_iou_threshold": 0.2,
                        "state_representation": "xcycwh",
                        "lost_track_buffer": 75,
                    },
                    "buffer_first": 0.15,
                    "buffer_second": 0.30,
                    "gated_assignment": True,
                    "recency_cascade": True,
                },
            },
            "limits": "Reuses pinned existing implementations without retraining or edits. Four methods on both strong-only and actual-weak input sets, all arms reported. Birth/high threshold stays .35. No truth, future frames or roster cap in runtime. Same per-clip selection gates as parent; both clips exposed development. This extends the initial screen after high-only modes failed, before weak-screen results. No automatic promotion.",
        },
    )


def plan():
    parent = parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(PARENT / "locked-plan.json") != record["parent_sha256"]:
        raise ValueError("Parent protocol changed")
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Motion method changed after lock")
    return record, parent


def replay(batches, config, spec):
    tracker = MotionCandidateTracker(
        replace(config.tracking, **spec["tracking"]),
        frame_rate=25,
        **{k: v for k, v in spec.items() if k != "tracking"},
    )
    output = []
    for frame, batch in sorted(batches.items()):
        rows = tracker.update(batch, timestamp_seconds=frame / 25)
        sources = {d.detection_id: d for d in batch}
        for row in rows:
            if (
                replace(row, track_id=sources[row.detection_id].track_id)
                != sources[row.detection_id]
            ):
                raise ValueError("Motion method altered a measured source")
        output.extend(rows)
    return output


def screen(*, weak):
    record, parent = plan()
    destination = OUT / ("weak-screen" if weak else "high-screen")
    destination.mkdir(exist_ok=False)
    report = {}
    for match in parent["inputs"]:
        batches, config = source_batches(match, parent, weak=weak)
        truth = truth_for(parent["sources"][match]["labels"], list(batches))
        folder = destination / match
        folder.mkdir()
        report[match] = {}
        for name, spec in record["profiles"].items():
            started = time.perf_counter()
            rows = replay(batches, config, spec)
            seconds = time.perf_counter() - started
            prefixes = []
            for stop in [250, 500]:
                prefix = replay({f: r for f, r in batches.items() if f < stop}, config, spec)
                if prefix != [r for r in rows if r.frame_index < stop]:
                    raise ValueError("Causal motion method depends on future observations")
                prefixes.append(stop)
            path = folder / f"{name}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            metrics = evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            report[match][name] = {
                "metrics": metrics,
                "guards": guards(metrics, parent["inputs"][match]["controls"]),
                "association_seconds": seconds,
                "prefixes_verified": prefixes,
                "tracked_sha256": sha256_file(path),
            }
            print(
                "MOTION RECOVERY",
                match,
                "weak" if weak else "high",
                name,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
    write(destination / "comparison.json", {"sequences": report, "default_changed": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "high", "weak"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        screen(weak=stage == "weak")
