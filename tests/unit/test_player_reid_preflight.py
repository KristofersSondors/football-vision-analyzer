import importlib.util
from pathlib import Path

import pytest


def module():
    source = Path(__file__).resolve().parents[2] / "scripts/preflight_player_reid.py"
    spec = importlib.util.spec_from_file_location("player_reid_preflight", source)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_reid_preflight_counts_real_identity_labels(tmp_path):
    labels = tmp_path / "players.txt"
    labels.write_text("0,1,10,20,15,50\n0,2,40,20,15,30\n1,1,11,20,15,50\n")
    result = module().inspect_mot(labels)
    assert result["identities"] == 2 and result["frames"] == 2
    assert result["observations"] == 3 and result["fraction_height_under_48"] == pytest.approx(
        1 / 3
    )


@pytest.mark.parametrize(
    "rows",
    [
        "0,1,10,20,15,50\n0,1,10,20,15,50\n",
        "0,1,10,20,-15,50\n",
        "0,1.5,10,20,15,50\n",
        "0,1,10,20,nan,50\n",
    ],
)
def test_reid_preflight_rejects_broken_identity_labels(tmp_path, rows):
    labels = tmp_path / "players.txt"
    labels.write_text(rows)
    with pytest.raises(ValueError):
        module().inspect_mot(labels)
