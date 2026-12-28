import json
from pathlib import Path

import numpy as np
import pytest

from football_vision.common.config import load_config
from football_vision.common.detection_cache import read_detection_batches
from football_vision.common.schemas import Detection
from football_vision.tracking.bytetrack_contrastive import (
    ContrastiveByteTrack,
    ContrastiveGateConfig,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/player-tracking/contrastive-bytetrack-v1"
SPORTS = OUT.parent / "sportsreid-player-comparison-v1"
pytestmark = pytest.mark.skipif(
    not (OUT / "screen/comparison.json").is_file(), reason="Optional research caches not staged"
)


@pytest.mark.parametrize("name", ["night-0-749", "day-3250-3999"])
@pytest.mark.parametrize("mode", ["veto", "rank"])
def test_contrastive_gate_cannot_use_future_frames(name, mode):
    plan = json.loads((OUT / "locked-plan.json").read_text())
    spec = plan["sources"][name]
    batches = read_detection_batches(Path(plan["inputs"][name]["batches"]["path"]))
    # Historical experiment reader explicitly retained only the >=.35 player input.
    batches = {
        f: [d for d in batch if d.label == "player" and d.confidence >= 0.35]
        for f, batch in batches.items()
    }
    frames = list(batches)[:250]
    settings = plan["arms"][f"sports-{mode}"]
    tracker = ContrastiveByteTrack(
        load_config(ROOT / spec["config"]).tracking,
        frame_rate=25,
        image_size=(3840, 1906) if name.startswith("night") else (4096, 1080),
        gate=ContrastiveGateConfig(**settings["gate"]),
    )
    folder = SPORTS / "features/sports" / name
    order = json.loads((folder / "row-order.json").read_text())
    output = []
    with np.load(folder / "embeddings.npz", allow_pickle=False) as vectors:
        for f in frames:
            assert order[str(f)] == [d.detection_id for d in batches[f]]
            output.extend(
                tracker.update(batches[f], timestamp_seconds=f / 25, embeddings=vectors[str(f)])
            )
    complete = [
        Detection.from_dict(json.loads(line))
        for line in (OUT / "screen" / name / f"sports-{mode}.jsonl").read_text().splitlines()
    ]
    assert output == [d for d in complete if d.frame_index <= frames[-1]]
