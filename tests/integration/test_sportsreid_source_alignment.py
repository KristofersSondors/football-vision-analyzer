import json
from pathlib import Path

import numpy as np
import pytest

from football_vision.common.schemas import Detection
from football_vision.tracking.boxmot_reid import LearnedReIDTracker
from football_vision.tracking.reid_experiment import DescriptorExperimentTracker

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/player-tracking/sportsreid-player-comparison-v1"


def read_rows(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def load_batches(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {r["frame_index"]: [Detection.from_dict(d) for d in r["detections"]] for r in rows}


def load_features(encoder, name, batches):
    folder = OUT / "features" / encoder / name
    order = json.loads((folder / "row-order.json").read_text())
    assert order == {str(f): [d.detection_id for d in batch] for f, batch in batches.items()}
    with np.load(folder / "embeddings.npz", allow_pickle=False) as cache:
        return {int(f): cache[f].copy() for f in cache.files}


def run_association(batches, features, settings, plan):
    encoder = settings["encoder"]
    tracker = DescriptorExperimentTracker(
        dependency_root=ROOT / "outputs/dependencies",
        weights=Path(plan["models"][encoder or "generic"]["weights"]),
        with_reid=encoder is not None,
        appearance_threshold=settings["threshold"],
    )
    output = []
    for frame, batch in batches.items():
        output.extend(
            tracker.update(
                batch, timestamp_seconds=frame / 25, embeddings=features[frame] if encoder else None
            )
        )
    assert tracker._tracker._reid_encoder is None
    return output, {}


pytestmark = pytest.mark.skipif(
    not (OUT / "screen/comparison.json").is_file(),
    reason="Optional football encoder experiment not staged",
)


@pytest.mark.parametrize("name", ["night-0-749", "day-3250-3999"])
@pytest.mark.parametrize("arm", ["generic-025", "sports-025", "generic-040", "sports-040"])
def test_causal_descriptor_tracking_prefix_is_independent_of_later_frames(name, arm):
    plan = json.loads((OUT / "locked-plan.json").read_text())
    batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
    settings = plan["association_arms"][arm]
    features = load_features(settings["encoder"], name, batches)
    complete = read_rows(OUT / "screen" / name / f"{arm}.jsonl")
    for length in [200, 500]:
        frames = list(batches)[:length]
        prefix = {f: batches[f] for f in frames}
        result, _ = run_association(prefix, features, settings, plan)
        assert result == [d for d in complete if d.frame_index <= frames[-1]]


@pytest.mark.parametrize("with_reid", [False, True])
def test_default_research_configuration_reproduces_the_existing_adapter(with_reid):
    plan = json.loads((OUT / "locked-plan.json").read_text())
    name = "night-0-749"
    batches = load_batches(Path(plan["inputs"][name]["batches"]["path"]))
    features = load_features("generic", name, batches)
    frames = list(batches)[:200]
    prefix = {f: batches[f] for f in frames}
    expected = LearnedReIDTracker(
        dependency_root=ROOT / "outputs/dependencies",
        weights=Path(plan["models"]["generic"]["weights"]),
        with_reid=with_reid,
    )
    original = []
    for f in frames:
        original.extend(
            expected.update(
                prefix[f],
                frame=None,
                timestamp_seconds=f / 25,
                embeddings=features[f] if with_reid else None,
            )
        )
    actual, _ = run_association(
        prefix, features, {"encoder": "generic" if with_reid else None, "threshold": 0.25}, plan
    )
    assert original == actual
