"""Reproduce scores and independently re-encode source crops for the view-check pilot."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_lookahead import read_rows
from benchmark_verified_player_lookahead import OUT, ROOT, check_plan, load_features
from run_player_reid_head_pilot import load_backend
from verify_long_player_lookahead import METRICS

from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    clean_view_flags,
    resolve_verified_lookahead,
)


def main():
    plan = check_plan()
    target = OUT / "verification-v3"
    target.mkdir(exist_ok=False)
    report = json.loads((OUT / "screen/comparison.json").read_text())
    torch.set_num_threads(4)
    encoder = load_backend()
    receipts, encodings, aligned = [], [], 0
    for name, spec in plan["sources"].items():
        rows = read_rows(Path(plan["inputs"][name]["path"]))
        sources = {d.detection_id: d for d in rows}
        features = load_features(name)
        lineage = json.loads((OUT / "features" / f"{name}-lineage.json").read_text())
        if {r["detection_id"] for r in lineage} != set(features) or len(lineage) != len(features):
            raise ValueError("Clean descriptor row alignment changed")
        capture = cv2.VideoCapture(spec["video"])
        width, height = int(capture.get(3)), int(capture.get(4))
        grouped = {}
        for d in rows:
            grouped.setdefault(d.frame_index, []).append(d)
        permitted = set()
        for batch in grouped.values():
            permitted.update(
                d.detection_id
                for d, clean in zip(batch, clean_view_flags(batch), strict=True)
                if clean
                and d.track_id is not None
                and d.bbox.x1 >= 0
                and d.bbox.y1 >= 0
                and d.bbox.x2 <= width
                and d.bbox.y2 <= height
            )
        if permitted != set(features):
            raise ValueError("Feature cache does not exactly match clean geometric admission")
        for receipt in lineage:
            d = sources[receipt["detection_id"]]
            if receipt["frame"] != d.frame_index or receipt["bbox_xyxy"] != [
                d.bbox.x1,
                d.bbox.y1,
                d.bbox.x2,
                d.bbox.y2,
            ]:
                raise ValueError("Feature crop does not match a measured source box")
        aligned += len(lineage)
        # Independent native-video reads and descriptor calls, no GT crops.
        available_frames = [
            f for f in sorted(grouped) if sum(d.detection_id in features for d in grouped[f]) >= 4
        ]
        sample_frames = available_frames[:: max(1, len(available_frames) // 3)][:3]
        if len(sample_frames) != 3:
            raise ValueError("Need three separated frames with four clean crops each")
        try:
            for frame in sample_frames:
                selected = [d for d in grouped[frame] if d.detection_id in features]
                if not selected:
                    raise ValueError("No clean source crops available for neural verification")
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Re-encoding source seek mismatch")
                boxes = np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in selected], np.float32
                )
                reproduced = encoder.get_features(boxes, image)
                for d, vector in list(zip(selected, reproduced, strict=True))[:4]:
                    if not np.allclose(vector, features[d.detection_id], atol=1e-5, rtol=1e-5):
                        raise ValueError(
                            f"Native crop descriptor did not reproduce: {name} frame={frame}, "
                            f"maxdiff={np.max(np.abs(vector - features[d.detection_id]))}, "
                            f"cosine={vector @ features[d.detection_id]}"
                        )
                    encodings.append(
                        {
                            "source": name,
                            "frame": frame,
                            "detection_id": d.detection_id,
                            "max_absolute_difference": float(
                                np.max(np.abs(vector - features[d.detection_id]))
                            ),
                        }
                    )
        finally:
            capture.release()
        frames = list(range(spec["start"], spec["stop"]))
        truth = truth_for(spec["labels"], frames)
        for arm, settings in plan["arms"].items():
            result, audit = resolve_verified_lookahead(
                rows,
                frames=frames,
                frame_rate=25,
                config=LookaheadConfig(**plan["motion"]),
                clean_features=features,
                verification=ViewVerificationConfig(**settings),
                horizons=tuple(plan["horizons"]),
            )
            if result != read_rows(OUT / "screen" / name / f"{arm}.jsonl"):
                raise ValueError("Verified identity predictions differ")
            saved_audit = json.loads((OUT / "screen" / name / f"{arm}-audit.json").read_text())
            if audit != {k: v for k, v in saved_audit.items() if k != "resolver_seconds"}:
                raise ValueError("Verified decision audit differs")
            if any(replace(b, track_id=a.track_id) != a for a, b in zip(rows, result, strict=True)):
                raise ValueError("A measured coordinate/confidence/flag changed")
            if audit["maximum_future_evidence_seconds"] > 10:
                raise ValueError("Exceeded declared future evidence")
            for event in audit["events"]:
                for attempt in event["attempts"]:
                    if (attempt["decision_frame"] - event["start_frame"]) / 25 != attempt[
                        "seconds"
                    ]:
                        raise ValueError("Deadline does not match source time")
                    for segment in attempt.get("view_verification", {}).get("segments", []):
                        if any(
                            f >= event["start_frame"]
                            for bank in segment["gallery_frames"]
                            for f in bank
                        ):
                            raise ValueError("Incoming view memory leaked future observations")
                        if any(
                            sources[i].frame_index > attempt["decision_frame"]
                            for i in segment["clean_observation_ids"]
                        ):
                            raise ValueError("Changed-segment views leaked beyond deadline")
            metrics = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            if any(
                not np.isclose(metrics[k], report["clips"][name][arm][k], atol=1e-12, rtol=0)
                for k in METRICS
            ):
                raise ValueError("Official metric values differ")
            receipts.append(
                {
                    "source": name,
                    "arm": arm,
                    "exact_predictions_and_audit": True,
                    "official_metrics_reproduced": True,
                    "measured_fields_unchanged": True,
                }
            )
        print("Verified clean views and both arms:", name, flush=True)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "scripts/inspect_player_lookahead_encounters.py",
        ROOT / "tests/unit/test_verified_player_lookahead.py",
        ROOT / "tests/integration/test_verified_lookahead_window_invariants.py",
    ]:
        relative = path.relative_to(ROOT)
        dest = target / "source-snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[relative.as_posix()] = sha256_file(path)
    (target / "verification.json").write_text(
        json.dumps(
            {
                "results": receipts,
                "aligned_clean_descriptors": aligned,
                "independently_reencoded_crops": encodings,
                "source_sha256": hashes,
                "default_changed": False,
                "final_reserve_opened": False,
                "limits": "Full cached identity/metric replay plus 24 separately encoded native-video crops; "
                "not a second full neural inference or unseen-game validation.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
