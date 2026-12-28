"""Actual old-model recovery supported by the adapted model and temporal stability."""

from dataclasses import replace

from football_vision.detection.player_ensemble import merge_player_detectors
from football_vision.detection.postprocess import _intersection_over_union


def corroborated_model_recovery(
    strong_batches,
    supporting_batches,
    original_batches,
    *,
    original_floor=0.7,
    support_floor=0.15,
    minimum_run=3,
):
    """Preserve every strong adapted-model box; add only corroborated measurements.

    The original stream must be causal source-aligned observations with raw
    ByteTrack IDs. Its IDs are used for a consecutive-frame stability gate only,
    never exported as adapted-model player identities. No confidence is changed.
    """
    if not 0.35 <= original_floor <= 1 or not 0 <= support_floor < 0.35:
        raise ValueError("Invalid model-specific score floor")
    if type(minimum_run) is not int or minimum_run < 2:
        raise ValueError("Require at least two consecutive observations")
    if set(strong_batches) != set(supporting_batches) or set(strong_batches) != set(
        original_batches
    ):
        raise ValueError("Model streams must cover identical source frames")
    counters, result, admitted = {}, {}, []
    for frame in sorted(strong_batches):
        strong, support, original = (
            strong_batches[frame],
            supporting_batches[frame],
            original_batches[frame],
        )
        if any(row.frame_index != frame for row in [*strong, *support, *original]):
            raise ValueError("A source observation is misaligned")
        if len({row.timestamp_seconds for row in [*strong, *support, *original]}) > 1:
            raise ValueError("Source timestamps differ between models")
        if any(row.track_id is not None for row in [*strong, *support]):
            raise ValueError("Adapted-model evidence must be untracked measurements")
        if len({r.track_id for r in original if r.track_id is not None}) != sum(
            r.track_id is not None for r in original
        ):
            raise ValueError("Original tracker repeats an identity in a frame")
        candidates, current = [], {}
        for row in original:
            if (
                row.track_id is None
                or row.confidence < original_floor
                or not row.field_filter_accepted
                or row.participant_status == "off_field"
            ):
                continue
            if not any(
                other.confidence >= support_floor
                and other.label == "player"
                and other.field_filter_accepted
                and other.participant_status != "off_field"
                and _intersection_over_union(row.bbox, other.bbox) >= 0.5
                for other in support
            ):
                continue
            previous_frame, length = counters.get(row.track_id, (-2, 0))
            current[row.track_id] = (frame, length + 1 if previous_frame == frame - 1 else 1)
            if current[row.track_id][1] >= minimum_run:
                candidates.append(replace(row, track_id=None, raw_track_id=None))
        counters = current
        merged = merge_player_detectors(strong, candidates, minimum_confidence=original_floor)
        original_by_id = {row.detection_id: row for row in original}
        output = list(strong)
        for row in merged[len(strong) :]:
            identifier = row.detection_id.removeprefix("trained-player-")
            source = original_by_id[identifier]
            recovered = replace(row, detection_id="original-recovery-" + identifier)
            if (
                replace(
                    recovered,
                    detection_id=source.detection_id,
                    track_id=source.track_id,
                    raw_track_id=source.raw_track_id,
                )
                != source
            ):
                raise ValueError("Corroboration changed a measured source field")
            output.append(recovered)
            admitted.append(
                {
                    "source_id": identifier,
                    "recovery_id": recovered.detection_id,
                    "original_raw_identity": source.track_id,
                }
            )
        if len({row.detection_id for row in output}) != len(output):
            raise ValueError("Recovery provenance IDs collide")
        result[frame] = output
    return result, {
        "additions": admitted,
        "added_actual_observations": len(admitted),
        "strong_measurements_unchanged": True,
        "causal_gate": True,
        "limits": "Two related detector checkpoints, not independent statistical evidence. No learned identity or raw-ID transfer. No truth, future frames, synthetic boxes, score changes or player-count cap.",
    }
