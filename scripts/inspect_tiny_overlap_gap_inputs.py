"""Describe accepted detector availability inside official GT-matching gaps."""

import json
from collections import Counter
from pathlib import Path

import benchmark_tiny_overlap_tracking as experiment
import numpy as np
from benchmark_native_player_details import truth_for
from benchmark_spatial_player_tracking import input_batches

from football_vision.evaluation.player_identity import box_iou_matrix
from football_vision.pipeline import sha256_file


def main():
    plan = experiment.checked_plan()
    source = experiment.training.OUT / "switch-cause-inspection-v2/diagnosis.json"
    audit = json.loads(source.read_text())
    result = {}
    for name, spec in plan["sources"].items():
        events = audit["sources"][name]["causal"]["events"]
        batches = input_batches(plan, name)
        truth = truth_for(spec["labels"], list(batches))
        lookup = {}
        for frame, rows in batches.items():
            overlaps = box_iou_matrix(
                np.asarray([box for _, box in truth[frame]]),
                np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows]),
            )
            for i, (identity, _) in enumerate(truth[frame]):
                best = int(np.argmax(overlaps[i])) if rows else None
                lookup[(frame, identity)] = (
                    float(overlaps[i, best]) if best is not None else 0.0,
                    bool(best is not None and (overlaps[:, best] >= 0.5).sum() == 1),
                )
        counts, details = Counter(), []
        for event in events:
            frames = list(range(event["previous_matched_frame"] + 1, event["frame"]))
            if not frames:
                continue
            states = [lookup[(frame, event["publisher_identity"])] for frame in frames]
            available = sum(overlap >= 0.5 for overlap, _ in states)
            unique = sum(overlap >= 0.5 and exclusive for overlap, exclusive in states)
            category = (
                "all_gap_frames_have_a_source_box"
                if available == len(frames)
                else "at_least_one_gap_frame_lacks_a_source_box"
            )
            counts[category] += 1
            if available == 0:
                counts["no_gap_frame_has_a_source_box"] += 1
            if unique == len(frames):
                counts["all_gap_frames_have_an_unambiguous_source_box"] += 1
            counts["gap_frame_player_instances"] += len(frames)
            counts["gap_instances_with_source_box"] += available
            details.append(
                {
                    "switch_frame": event["frame"],
                    "publisher_identity": event["publisher_identity"],
                    "gap_frames": len(frames),
                    "source_available_frames": available,
                    "unambiguous_source_frames": unique,
                }
            )
        result[name] = {"counts": dict(counts), "events": details}
        print("SOURCE AVAILABILITY INSIDE MATCH GAPS", name, dict(counts), flush=True)
    target = source.parent / "detector-gap-inputs.json"
    with target.open("x") as stream:
        json.dump(
            {
                "sources": result,
                "switch_diagnosis_sha256": sha256_file(source),
                "script_sha256": sha256_file(Path(__file__)),
                "runtime_changed": False,
                "limits": "Accepted >=.35 source boxes after the existing NMS/field filter, evaluated at IoU>=.5 against each labelled player inside official matching gaps. Absence combines misses, localisation and upstream filtering; it does not prove invisibility or a particular detector cause. Available boxes may still be ambiguous with another player. Descriptive post-hoc evidence, never input to a tracker.",
            },
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
