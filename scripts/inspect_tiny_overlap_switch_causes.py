"""Read-only observer of unmodified official CLEAR switch events; no runtime GT."""

import json
import sys
from collections import Counter
from pathlib import Path

import benchmark_tiny_overlap_tracking as experiment
import numpy as np
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import box_iou_matrix, evaluate_identities
from football_vision.pipeline import sha256_file


def observe(records, truth, frames, *, root):
    """Observe CLEAR locals after it chooses matches, without changing decisions."""
    clear_file = root / "trackeval/metrics/clear.py"
    switch_line = next(
        n
        for n, line in enumerate(clear_file.read_text().splitlines(), 1)
        if "res['IDSW'] +=" in line
    )
    gt_keys = sorted({identity for frame in frames for identity, _ in truth[frame]})
    pred_keys = sorted(
        {
            d.track_id
            for d in records
            if d.track_id is not None
            and d.label == "player"
            and d.field_filter_accepted
            and d.participant_status != "off_field"
        }
    )
    first_seen = {
        identity: min(d.frame_index for d in records if d.track_id == identity)
        for identity in pred_keys
    }
    previous_matches, events = {}, []

    def observer(frame, event, _arg):
        if (
            frame.f_code.co_name != "eval_sequence"
            or Path(frame.f_code.co_filename).resolve() != clear_file.resolve()
        ):
            return None
        if event == "line" and frame.f_lineno == switch_line:
            local = frame.f_locals
            source_frame = frames[int(local["t"])]
            matches = {
                gt_keys[int(g)]: pred_keys[int(p)]
                for g, p in zip(local["matched_gt_ids"], local["matched_tracker_ids"], strict=True)
            }
            inverse = {p: g for g, p in matches.items()}
            active = {pred_keys[int(p)] for p in local["tracker_ids_t"]}
            for g, flag in zip(local["matched_gt_ids"], local["is_idsw"], strict=True):
                identity = gt_keys[int(g)]
                current = matches[identity]
                if flag:
                    old_frame, old_id = previous_matches[identity]
                    boxes = np.asarray([b for _, b in truth[source_frame]])
                    location = next(
                        i for i, (key, _) in enumerate(truth[source_frame]) if key == identity
                    )
                    overlaps = box_iou_matrix(boxes[location : location + 1], boxes)[0]
                    overlaps[location] = 0
                    height = float(boxes[location, 3] - boxes[location, 1])
                    events.append(
                        {
                            "frame": source_frame,
                            "publisher_identity": identity,
                            "previous_track_id": old_id,
                            "current_track_id": current,
                            "previous_matched_frame": old_frame,
                            "unmatched_frame_gap": source_frame - old_frame - 1,
                            "current_id_first_observed": first_seen[current],
                            "current_id_first_observed_after_previous_match": first_seen[current]
                            > old_frame,
                            "previous_id_still_observed": old_id in active,
                            "previous_id_now_matches_other_labelled_player": old_id in inverse
                            and inverse[old_id] != identity,
                            "native_height": height,
                            "maximum_other_gt_iou": float(overlaps.max()),
                            "tiny_or_overlapping": bool(height < 40 or overlaps.max() >= 0.1),
                        }
                    )
                previous_matches[identity] = (source_frame, current)
        return observer

    original_trace = sys.gettrace()
    try:
        sys.settrace(observer)
        metrics = evaluate_identities(records, truth, frames, trackeval_root=root)
    finally:
        sys.settrace(original_trace)
    if len(events) != metrics["IDSW"]:
        raise ValueError("Observed switch events do not sum to official CLEAR result")
    categories = Counter()
    for event in events:
        categories[
            "tiny_or_overlapping" if event["tiny_or_overlapping"] else "larger_separate"
        ] += 1
        categories[
            "with_match_gap" if event["unmatched_frame_gap"] > 0 else "consecutive_frame_match"
        ] += 1
        categories[
            "newly_observed_destination_id"
            if event["current_id_first_observed_after_previous_match"]
            else "existing_destination_id"
        ] += 1
        if event["previous_id_now_matches_other_labelled_player"]:
            categories["old_id_now_matches_other_player"] += 1
    return {"official_metrics": metrics, "switch_categories": dict(categories), "events": events}


def main():
    plan = experiment.checked_plan()
    target = experiment.training.OUT / "switch-cause-inspection-v2"
    target.mkdir(exist_ok=False)
    expected = json.loads((experiment.OUT / "screen/comparison.json").read_text())
    causal = json.loads(Path(plan["controls"]["causal"]["path"]).read_text())
    root = experiment.ROOT / "outputs/dependencies/TrackEval"
    original_hash = sha256_file(root / "trackeval/metrics/clear.py")
    report = {}
    for name, spec in plan["sources"].items():
        frames = list(range(spec["start"], spec["stop"]))
        truth = truth_for(spec["labels"], frames)
        report[name] = {}
        for arm in ["causal", "native-control-veto", "quality-aware-veto"]:
            path = (
                Path(plan["inputs"][name]["forward"]["path"])
                if arm == "causal"
                else experiment.OUT / "screen" / name / (arm + ".jsonl")
            )
            result = observe(read_rows(path), truth, frames, root=root)
            reference = (
                causal["clips"][name]["0"] if arm == "causal" else expected["clips"][name][arm]
            )
            if any(
                not np.isclose(result["official_metrics"][k], reference[k], atol=1e-12, rtol=0)
                for k in METRICS
            ):
                raise ValueError("Switch observer changed an official metric")
            report[name][arm] = result
            print("OFFICIAL SWITCH CAUSES", name, arm, result["switch_categories"], flush=True)
    if sha256_file(root / "trackeval/metrics/clear.py") != original_hash:
        raise ValueError("Official CLEAR implementation was modified")
    (target / "diagnosis.json").write_text(
        json.dumps(
            {
                "sources": report,
                "official_clear_sha256": original_hash,
                "script_sha256": sha256_file(Path(__file__)),
                "runtime_changed": False,
                "limits": "Read-only Python trace observer reads official CLEAR match/switch locals after matching. No metric source or matching decisions are changed. First-observed destination ID is an output-publication fact, not proof of internal track-birth cause. Gaps and crop-size/overlap are descriptive and not causal intervention evidence. Ground truth is used only in this post-hoc diagnosis.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
