import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("identity_export",Path(__file__).parents[2]/"scripts/export_candidate_identity_set.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("votes,expected",[( ["ball","ball"],"ball"),(["boot"],"boot"),
    (["ball","boot"],None),(["boot","uncertain"],None),(["uncertain"],None)])
def test_uncertainty_and_conflicts_withheld(votes,expected):
    assert module.resolve_votes(votes) == expected


def test_unknown_labels_rejected():
    with pytest.raises(ValueError):
        module.resolve_votes(["probably_ball"])


def test_escaped_image_rejected(tmp_path):
    outside = tmp_path/"outside.png"
    outside.write_bytes(b"x")
    root = tmp_path/"root"
    root.mkdir()
    with pytest.raises(ValueError):
        module.contained_file(root,"../outside.png")
