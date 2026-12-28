"""Full-game discovery must avoid existing native-frame moments."""

import importlib.util
from itertools import pairwise
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/discover_restored_full_games.py"
SPEC = importlib.util.spec_from_file_location("restored_discovery", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_discovery_is_deterministic_unique_and_separated():
    result = MODULE.separated_frames(60 * 3600, 60, [10000, 10001, 15000], quota=50)
    assert result == MODULE.separated_frames(60 * 3600, 60, [15000, 10001, 10000], quota=50)
    assert len(result) == len(set(result)) == 50
    assert all(b - a >= 20 * 60 for a, b in pairwise(result))
    assert all(abs(frame - old) > 8 * 60 for frame in result for old in (10000, 10001, 15000))


def test_discovery_does_not_fill_fully_occupied_video():
    assert MODULE.separated_frames(60 * 300, 60, range(0, 60 * 300, 60), quota=5) == []


def test_discovery_has_bounded_video_endpoints():
    result = MODULE.separated_frames(60 * 1200, 60, [], quota=10)
    assert min(result) >= 90 * 60 and max(result) <= 60 * 1200 - 90 * 60
