import json
from dataclasses import replace
from pathlib import Path

import pytest

from football_vision.common.schemas import Detection
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "outputs/player-tracking/lookahead-player-fragments-v1"
pytestmark = pytest.mark.skipif(
    not (FOLDER / "locked-plan.json").exists(),
    reason="Optional real-footage lookahead cache not staged",
)


@pytest.mark.parametrize(
    "clip",
    [
        "first",
        "later",
        "exposed-2250",
        "exposed-5250",
        "exposed-5750",
        "day-validation-118575",
        "day-existing-confirm-3250",
    ],
)
@pytest.mark.parametrize("seconds", [1, 2])
def test_real_committed_prefix_is_unchanged_by_additional_future_frames(clip, seconds):
    spec = json.loads((FOLDER / "locked-plan.json").read_text())["sources"][clip]
    rows = [
        Detection.from_dict(json.loads(line))
        for line in Path(spec["predictions"]).read_text().splitlines()
    ]
    frames = list(range(spec["start"], spec["stop"]))
    parameters = LookaheadConfig(seconds=seconds, maximum_missing_seconds=0.8)
    complete, _ = resolve_fragment_lookahead(rows, frames=frames, frame_rate=25, config=parameters)
    for length in [170, 220]:
        prefix_frames = frames[:length]
        prefix_rows = [d for d in rows if d.frame_index <= prefix_frames[-1]]
        prefix, audit = resolve_fragment_lookahead(
            prefix_rows, frames=prefix_frames, frame_rate=25, config=parameters
        )
        finalized = audit["finalized_through_frame"]
        assert [d for d in complete if d.frame_index <= finalized] == [
            d for d in prefix if d.frame_index <= finalized
        ]
        assert audit["maximum_future_evidence_seconds"] <= seconds
    assert all(replace(b, track_id=a.track_id) == a for a, b in zip(rows, complete, strict=True))
