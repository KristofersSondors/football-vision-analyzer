import json
from pathlib import Path

import pytest

from football_vision.common.schemas import Detection
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_adaptive import resolve_adaptive_lookahead
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/player-tracking/long-player-lookahead-v1"
pytestmark = pytest.mark.skipif(
    not (OUT / "screen/comparison.json").is_file(),
    reason="Optional continuous long-window experiment not staged",
)


@pytest.mark.parametrize("clip", ["night-0-749", "day-3250-3999"])
@pytest.mark.parametrize("seconds", [3, 5, 10])
def test_long_real_prefix_remains_stable_after_later_frames_are_added(clip, seconds):
    spec = json.loads((OUT / "locked-plan.json").read_text())["sources"][clip]
    frames = list(range(spec["start"], spec["stop"]))
    source = [
        Detection.from_dict(json.loads(line))
        for line in (OUT / "inputs" / clip / "forward.jsonl").read_text().splitlines()
    ]
    complete = [
        Detection.from_dict(json.loads(line))
        for line in (OUT / "screen" / clip / f"lookahead-{seconds}.jsonl").read_text().splitlines()
    ]
    for length in [500, 650]:
        prefix_frames = frames[:length]
        prefix = [d for d in source if d.frame_index <= prefix_frames[-1]]
        result, audit = resolve_fragment_lookahead(
            prefix,
            frames=prefix_frames,
            frame_rate=25,
            config=LookaheadConfig(seconds=seconds, maximum_missing_seconds=0.8),
        )
        finalized = audit["finalized_through_frame"]
        assert [d for d in result if d.frame_index <= finalized] == [
            d for d in complete if d.frame_index <= finalized
        ]
        assert audit["maximum_future_evidence_seconds"] <= seconds


@pytest.mark.parametrize("clip", ["night-0-749", "day-3250-3999"])
def test_adaptive_real_prefix_is_stable_outside_maximum_wait(clip):
    adaptive = OUT / "adaptive"
    if not (adaptive / "screen/comparison.json").is_file():
        pytest.skip("Optional adaptive policy has not been scored")
    plan = json.loads((adaptive / "locked-plan.json").read_text())
    spec = plan["sources"][clip]
    frames = list(range(spec["start"], spec["stop"]))
    source = [
        Detection.from_dict(json.loads(line))
        for line in (OUT / "inputs" / clip / "forward.jsonl").read_text().splitlines()
    ]
    complete = [
        Detection.from_dict(json.loads(line))
        for line in (adaptive / "screen" / clip / "detections.jsonl").read_text().splitlines()
    ]
    for length in [500, 650]:
        prefix_frames = frames[:length]
        result, audit = resolve_adaptive_lookahead(
            [d for d in source if d.frame_index <= prefix_frames[-1]],
            frames=prefix_frames,
            frame_rate=25,
            config=LookaheadConfig(**plan["config"]),
            horizons=tuple(plan["horizons"]),
        )
        finalized = audit["finalized_through_frame"]
        assert [d for d in result if d.frame_index <= finalized] == [
            d for d in complete if d.frame_index <= finalized
        ]
        assert audit["maximum_future_evidence_seconds"] <= 10
