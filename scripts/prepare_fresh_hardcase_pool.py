"""New training-only candidate moments; model proposals are never ground truth."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from prepare_next_ball_samples import SOURCES

from football_vision.common.config import load_config
from football_vision.ingestion import probe_video
from football_vision.training import prelabel_annotation_batch, prepare_annotation_batch
from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/fresh-hardcase-pool-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    registry = json.loads(
        (ROOT / "data/annotations/reviewed-200-round-v1/training-splits.json").read_text()
    )
    summary = (
        json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else []
    )
    for name in ("france", "soccertrack"):
        if any(record["source"] == name for record in summary):
            print(f"{name}: preserving completed batch", flush=True)
            continue
        if (OUT / f"{name}-plan.json").exists() or (
            ROOT / f"data/annotations/ball-fresh-{name}-100-v1"
        ).exists():
            raise ValueError("Partial batch exists; inspect before retrying")
        source = SOURCES[name]
        if sha256_file(source["path"]) != source["sha256"]:
            raise ValueError("Source changed")
        matches = [
            r
            for r in registry["splits"]["train"]["batches"]
            if source["sha256"] in (r.get("source_sha256"), r.get("parent_source_sha256"))
        ]
        match_ids = {r["source_match_id"] for r in matches}
        if len(match_ids) != 1:
            raise ValueError("Ambiguous training match")
        match = next(iter(match_ids))
        for split in ("valid", "test"):
            entry = registry["splits"][split]
            for r in entry.get("batches", [entry]):
                if match == r.get("source_match_id") or source["sha256"] in (
                    r.get("source_sha256"),
                    r.get("parent_source_sha256"),
                ):
                    raise ValueError("Source belongs to held-out split")
        # Inspect only training/pending batches with matching source metadata.
        times = []
        for folder in (ROOT / "data/annotations").iterdir():
            if not folder.is_dir() or "test" in folder.name or "valid" in folder.name:
                continue
            for filename in ("annotations.coco.json", "annotations.reviewed.coco.json"):
                path = folder / filename
                if not path.exists():
                    continue
                data = json.loads(path.read_text())
                info = data.get("info", {})
                if source["sha256"] in (
                    info.get("source_sha256"),
                    info.get("parent_source_sha256"),
                ):
                    times.extend(i["source_timestamp_seconds"] for i in data["images"])
        for r in matches:
            data = json.loads(
                (ROOT / r["batch_dir"] / "annotations.reviewed.coco.json").read_text()
            )
            times.extend(i["source_timestamp_seconds"] for i in data["images"])
        meta = probe_video(source["path"])
        end = (meta.frame_count - 1) / meta.fps
        anchors = [
            float(t)
            for t in np.arange(12, end - 12, 8)
            if all(abs(t + offset - old) >= 6 for old in times for offset in (0, 0.5))
        ]
        if len(anchors) < 50:
            anchors = [
                float(t)
                for t in np.arange(12, end - 12, 3)
                if all(abs(t + offset - old) >= 6 for old in times for offset in (0, 0.5))
            ]
        count = 50 if len(anchors) >= 50 else 10
        offsets = (0, 0.5) if count == 50 else tuple(i / 10 for i in range(10))
        anchors = [
            t
            for t in anchors
            if all(
                abs(round((t + offset) * meta.fps) / meta.fps - old) >= 6
                for old in times
                for offset in offsets
            )
        ]
        if len(anchors) < count:
            raise ValueError(f"Insufficient fresh moments: {len(anchors)}")
        anchors = [anchors[i] for i in np.linspace(0, len(anchors) - 1, count, dtype=int)]
        stamps = [round((t + offset) * meta.fps) / meta.fps for t in anchors for offset in offsets]
        if len(set(stamps)) != 100:
            raise ValueError("Sampling requires 100 unique frames")
        plan = {
            "schema_version": "1.0",
            "source_match_id": match,
            "source_sha256": source["sha256"],
            "timestamps": [
                {
                    "id": f"fresh-{i}",
                    "timestamp_seconds": t,
                    "reason": "New training-match candidate; inspect real ball and distractors; not reviewed",
                }
                for i, t in enumerate(stamps)
            ],
        }
        plan_path = OUT / f"{name}-plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        batch = ROOT / f"data/annotations/ball-fresh-{name}-100-v1"
        prepare_annotation_batch(source["path"], batch, task="ball", sampling_plan=plan_path)
        cfg = load_config(ROOT / "configs/ball-resolution-probe-1280.json").ball_detector
        cfg = replace(cfg, checkpoint_path=str(ROOT / cfg.checkpoint_path))
        print(f"{name}: 100 fresh frames extracted; generating draft candidates", flush=True)
        prelabel_annotation_batch(
            batch, threshold=0.15, detector_config=cfg, maximum_proposals_per_image=4
        )
        data = json.loads((batch / "annotations.coco.json").read_text())
        record = {
            "source": name,
            "batch": str(batch),
            "images": len(data["images"]),
            "proposals": len(data["annotations"]),
            "training_admitted": False,
            "new_match": False,
            "minimum_existing_moment_gap_seconds": min(
                abs(t - old) for t in stamps for old in times
            ),
            "note": "Candidate pool, not balanced negatives yet. No proposal means unknown, not absent. No human or assistant identity verification performed yet.",
        }
        summary.append(record)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
