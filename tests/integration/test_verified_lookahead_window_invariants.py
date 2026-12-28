import json
from pathlib import Path

import numpy as np
import pytest

from football_vision.common.schemas import Detection
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    resolve_verified_lookahead,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/player-tracking/verified-player-lookahead-v1"
pytestmark = pytest.mark.skipif(
    not (OUT / "screen/comparison.json").is_file(),
    reason="Optional verified-lookahead experiment not staged",
)


@pytest.mark.parametrize("name", ["night-0-749", "day-3250-3999"])
@pytest.mark.parametrize("arm", ["verified-moderate", "verified-conservative"])
def test_verified_real_committed_prefix_does_not_change_with_later_video(name, arm):
    plan = json.loads((OUT / "locked-plan.json").read_text())
    spec = plan["sources"][name]
    rows = [
        Detection.from_dict(json.loads(line))
        for line in Path(plan["inputs"][name]["path"]).read_text().splitlines()
    ]
    complete = [
        Detection.from_dict(json.loads(line))
        for line in (OUT / "screen" / name / f"{arm}.jsonl").read_text().splitlines()
    ]
    with np.load(OUT / "features" / f"{name}.npz", allow_pickle=False) as cache:
        features = dict(zip(cache["ids"].tolist(), cache["vectors"].copy(), strict=True))
    for count in [500, 650]:
        frames = list(range(spec["start"], spec["start"] + count))
        prefix = [d for d in rows if d.frame_index <= frames[-1]]
        ids = {d.detection_id for d in prefix}
        result, audit = resolve_verified_lookahead(
            prefix,
            frames=frames,
            frame_rate=25,
            config=LookaheadConfig(**plan["motion"]),
            clean_features={i: vector for i, vector in features.items() if i in ids},
            verification=ViewVerificationConfig(**plan["arms"][arm]),
            horizons=tuple(plan["horizons"]),
        )
        finalized = audit["finalized_through_frame"]
        assert [d for d in result if d.frame_index <= finalized] == [
            d for d in complete if d.frame_index <= finalized
        ]
        assert audit["maximum_future_evidence_seconds"] <= 10
