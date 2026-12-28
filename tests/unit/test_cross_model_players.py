from dataclasses import replace

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.cross_model_players import corroborated_model_recovery


def row(frame, *, identifier="x", confidence=0.8, track_id=None, x=100):
    return Detection(
        f"{identifier}-{frame}",
        frame,
        frame / 25,
        "player",
        confidence,
        BoundingBox(x, 10, x + 20, 70),
        track_id=track_id,
    )


def fixture():
    strong = {f: [row(f, identifier="strong", x=0)] for f in range(5)}
    support = {f: [row(f, identifier="support", confidence=0.2)] for f in range(5)}
    original = {f: [row(f, identifier="old", track_id=9)] for f in range(5)}
    return strong, support, original


def test_real_cross_model_addition_requires_consecutive_support_and_preserves_fields():
    strong, support, original = fixture()
    output, audit = corroborated_model_recovery(strong, support, original)
    assert [len(output[f]) for f in output] == [1, 1, 2, 2, 2]
    assert audit["added_actual_observations"] == 3
    added = output[2][-1]
    assert added.track_id is None
    assert replace(added, detection_id=original[2][0].detection_id, track_id=9) == original[2][0]
    assert all(output[f][0] is strong[f][0] for f in output)


def test_no_support_low_scores_off_field_and_duplicate_person_are_not_admitted():
    for condition in ["no-support", "low-score", "off-field", "duplicate"]:
        strong, support, original = fixture()
        if condition == "no-support":
            support = {f: [] for f in support}
        if condition == "low-score":
            original = {f: [replace(rows[0], confidence=0.5)] for f, rows in original.items()}
        if condition == "off-field":
            original = {
                f: [replace(rows[0], field_filter_accepted=False)] for f, rows in original.items()
            }
        if condition == "duplicate":
            strong = {f: [row(f, identifier="strong")] for f in strong}
        output, audit = corroborated_model_recovery(strong, support, original)
        assert output == strong
        assert audit["added_actual_observations"] == 0


def test_causal_prefix_and_broken_support_run():
    strong, support, original = fixture()
    support[2] = []
    output, audit = corroborated_model_recovery(strong, support, original)
    assert audit["added_actual_observations"] == 0
    prefix = [{f: rows for f, rows in b.items() if f < 3} for b in [strong, support, original]]
    short, _ = corroborated_model_recovery(*prefix)
    assert short == {f: rows for f, rows in output.items() if f < 3}
