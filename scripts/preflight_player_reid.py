"""Read-only player-identity training preflight, separate from ball-training readiness."""

import argparse
import json
from pathlib import Path

import numpy as np

from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def inspect_mot(path: Path) -> dict:
    data = np.loadtxt(path, delimiter=",")
    data = np.atleast_2d(data)
    if data.shape[1] < 6 or not np.isfinite(data[:, :6]).all():
        raise ValueError("Invalid MOT player label columns")
    if (data[:, :2] < 0).any() or (data[:, :2] != np.floor(data[:, :2])).any():
        raise ValueError("MOT frames and identities must be nonnegative integers")
    if (data[:, 4:6] <= 0).any():
        raise ValueError("Nonpositive MOT player boxes")
    if len(np.unique(data[:, :2], axis=0)) != len(data):
        raise ValueError("Duplicate frame/player identity")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "observations": len(data),
        "identities": len(np.unique(data[:, 1])),
        "frames": len(np.unique(data[:, 0])),
        "frame_range_inclusive": [int(data[:, 0].min()), int(data[:, 0].max())],
        "height_pixels_median": float(np.median(data[:, 5])),
        "fraction_height_under_48": float(np.mean(data[:, 5] < 48)),
        "team_and_role_ground_truth": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise ValueError("Use a fresh report path; existing evidence is never overwritten")
    labels = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
    imports = json.loads((labels.parent / "import-manifest.json").read_text())
    if sha256_file(labels) != imports["labels_sha256"]:
        raise ValueError("Imported identity labels changed")
    matches = [{"match_id": "117092", "publisher_split": "train", **inspect_mot(labels)}]
    corpus = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
    for match in ["118575", "118576"]:
        preview = corpus / match / "alignment"
        if not (preview / "visual-review.json").is_file():
            continue
        manifest = preview / "manifest.json"
        review = json.loads((preview / "visual-review.json").read_text())
        record = json.loads(manifest.read_text())
        if review["source_manifest_sha256"] != sha256_file(manifest):
            raise ValueError("Alignment review no longer matches source record")
        for path, checksum in [
            (record["video"], record["video_sha256"]),
            (record["labels"], record["labels_sha256"]),
        ]:
            if sha256_file(Path(path)) != checksum:
                raise ValueError("New identity source changed")
        matches.append(
            {
                "match_id": match,
                "publisher_split": "train",
                "alignment_status": "sampled_visual_check_accepted",
                **inspect_mot(Path(record["labels"])),
            }
        )
    pilot = ROOT / "outputs/player-tracking/reid-multimatch-pilot-v1/comparison.json"
    blockers = [
        "Final holdout 118577 is reserved but not staged or examined.",
        (
            "Day train/validation clips share venue/camera and may share real players; "
            "match-disjoint does not establish person- or venue-disjoint generalization."
        ),
    ]
    if len(matches) < 3:
        blockers.insert(0, "Not yet three imported and visually spot-checked player-ID matches.")
    report = {
        "ready_for_general_football_reid_training": False,
        "ready_for_controlled_multimatch_pilot": len(matches) >= 3,
        "usable_labelled_matches": matches,
        "available_player_boxes": sum(m["observations"] for m in matches),
        "available_source_frames": sum(m["frames"] for m in matches),
        "blockers": blockers,
        "latest_pilot_completed": pilot.is_file(),
        "latest_pilot_report": str(pilot) if pilot.is_file() else None,
        "current_pilot_split": {
            "train": ["117092", "118576"],
            "validation": ["118575"],
            "reserved_final": ["118577"],
        },
        "next_training_protocol": {
            "split_unit": "match, never random adjacent frames",
            "identity_namespace": "match_id:publisher_player_id, never infer cross-match identity",
            "minimum_corpus": "At least three labelled matches for disjoint train, validation, test; "
            "prefer several train matches and keep final test unopened.",
            "sampling": "Uniform identity sampling; separate same-kit negatives; clean torso/body "
            "crops first, then measured occlusion augmentation; no boot/ball labels as IDs.",
            "baselines": [
                "motion-only",
                "generic frozen OSNet",
                "football-finetuned same architecture",
            ],
            "stopping": "Use match-disjoint validation identity retrieval and tracking, not train loss alone",
            "metrics": [
                "IDF1",
                "HOTA/AssA",
                "IDSW",
                "player coverage",
                "unmatched people",
                "end-to-end FPS",
            ],
            "deployment": "Isolated weights and dependencies; explicit commercial license review; "
            "no promotion if staff/duplicates, coverage or identity guards regress.",
        },
        "existing_labels_or_split_registry_modified": False,
        "new_training_started_by_this_preflight": False,
        "scope": "This is a readiness report, not a model training run or a claim of improved accuracy.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
