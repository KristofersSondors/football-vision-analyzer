"""Reproduce cached candidate observations with final code and archive that code."""

import json
import shutil
from pathlib import Path

from benchmark_player_motion_candidates import BASE, ROOT, load_batches, replay

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file


def main():
    out = BASE / "motion-final-verification-v1"
    if out.exists() and any(out.iterdir()):
        raise ValueError("Verification output already contains evidence")
    out.mkdir(exist_ok=True)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    checks = []
    for name in ["motion-candidates-v3", "motion-candidates-round2-v1"]:
        experiment = BASE / name
        plan = json.loads((experiment / "locked-plan.json").read_text())
        if plan["pipeline"] != json.loads(json.dumps(config.to_dict())):
            raise ValueError("Selected player configuration changed")
        for clip, source in plan["sources"].items():
            path = Path(source["path"])
            if sha256_file(path) != source["sha256"]:
                raise ValueError("A source cache changed")
            batches = load_batches(path)
            for arm, settings in plan["arms"].items():
                actual, _ = replay(batches, config, arm, settings=settings)
                expected = [
                    Detection.from_dict(json.loads(line))
                    for line in (experiment / clip / arm / "detections.jsonl")
                    .read_text()
                    .splitlines()
                ]
                if actual != expected:
                    raise ValueError(f"Final source does not reproduce {name}/{clip}/{arm}")
                checks.append(
                    {
                        "experiment": name,
                        "clip": clip,
                        "arm": arm,
                        "identical_observations": len(actual),
                    }
                )
    fresh = BASE / "motion-fresh-window-v1"
    batches = load_batches(fresh / "raw-detections.jsonl")
    for arm, settings in [
        ("baseline", {}),
        ("cbiou-small", {"method": "cbiou", "buffers": [0.15, 0.30]}),
    ]:
        actual, _ = replay(batches, config, arm, settings=settings)
        expected = [
            Detection.from_dict(json.loads(line))
            for line in (fresh / arm / "detections.jsonl").read_text().splitlines()
        ]
        if actual != expected:
            raise ValueError("Fresh-window output was not reproduced")
        checks.append({"experiment": "fresh", "arm": arm, "identical_observations": len(actual)})
    source_files = [
        *[
            ROOT / "src/football_vision/tracking" / f
            for f in [
                "bytetrack.py",
                "motion_candidates.py",
                "player_observations.py",
                "bidirectional.py",
                "tracklet_linking.py",
            ]
        ],
        *[
            ROOT / "scripts" / f
            for f in [
                "benchmark_player_motion_candidates.py",
                "benchmark_player_candidate_repairs.py",
                "check_player_motion_fresh_window.py",
                "audit_player_filter_losses.py",
                "inspect_player_pitch_geometry.py",
                "render_player_motion_candidates.py",
                "preflight_player_reid.py",
                "verify_player_motion_artifacts.py",
            ]
        ],
    ]
    snapshot = out / "source-snapshot"
    snapshot.mkdir()
    hashes = {}
    for source in source_files:
        shutil.copy2(source, snapshot / source.name)
        hashes[source.name] = sha256_file(source)
    report = {
        "checks": checks,
        "replayed_arm_excerpts": len(checks),
        "identical_observations": sum(c["identical_observations"] for c in checks),
        "final_source_sha256": hashes,
        "why_final_snapshot": "Earlier locked source hashes include pre-formatting versions and "
        "a script before round-two CLI additions. Final outputs reproduced "
        "exactly with this archived source; parameters and guards unchanged.",
        "selected_configuration_unchanged": True,
        "training_started": False,
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "replayed_arm_excerpts",
                    "identical_observations",
                    "selected_configuration_unchanged",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
