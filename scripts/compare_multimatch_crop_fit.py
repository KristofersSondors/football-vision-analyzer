"""Compare like-for-like crop diagnostics without claiming generalization."""

import argparse
import json
from pathlib import Path

from football_vision.training.integrity import sha256_file


def row_identity(row):
    return row["frame"], row.get("image"), row["pixel_file_sha256"], row["target_xyxy"]


def compare(baseline, candidate):
    for key in ("protocol", "config_sha256", "boot_review_sha256", "boot_reference_report_sha256"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Diagnostic protocol differs: {key}")
    if baseline["matches"].keys() != candidate["matches"].keys():
        raise ValueError("Match sets differ")
    rows = []
    for name, old in baseline["matches"].items():
        new = candidate["matches"][name]
        if old["labels_sha256"] != new["labels_sha256"] or [
            row_identity(r) for r in old["rows"]
        ] != [row_identity(r) for r in new["rows"]]:
            raise ValueError("Positive crop pixels or labels differ")
        rows.append(
            {
                "match": name,
                "crops": old["crops"],
                "baseline": old["matched_at_threshold"],
                "candidate": new["matched_at_threshold"],
                "delta": {
                    t: new["matched_at_threshold"][t] - old["matched_at_threshold"][t]
                    for t in old["matched_at_threshold"]
                },
            }
        )
    if [row_identity(r) for r in baseline["boot_locations"]] != [
        row_identity(r) for r in candidate["boot_locations"]
    ]:
        raise ValueError("Boot diagnostic pixels or locations differ")
    return {
        "matches": rows,
        "boot_locations": len(baseline["boot_locations"]),
        "boot_hits_baseline": baseline["boot_hits_at_threshold"],
        "boot_hits_candidate": candidate["boot_hits_at_threshold"],
        "production_changed": False,
        "limitations": "Training-fit diagnostics only. Correlated, targeted positive crops cannot establish generalization or whole-video false-positive rate. Use the separate fixed-threshold Chelsea development comparison for the promotion screen; new-match testing is still required.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    report.update(
        baseline_report_sha256=sha256_file(args.baseline),
        candidate_report_sha256=sha256_file(args.candidate),
    )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
