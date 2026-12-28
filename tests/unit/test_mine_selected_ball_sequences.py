import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mine",Path(__file__).parents[2]/"scripts/mine_selected_ball_sequences.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_selects_actual_records_deduplicated_without_inventing_frames():
    rows = [{"label":"ball","track_id":1,"frame_index":f} for f in (80,90,120)]
    rows.append({"label":"player","track_id":2,"frame_index":95})
    result = module.select_records(rows,[81,82,95,110])
    assert result == rows[:3]


def test_no_selected_ball_rejected():
    with pytest.raises(ValueError):
        module.select_records([{"label":"ball","track_id":None}], [10])
