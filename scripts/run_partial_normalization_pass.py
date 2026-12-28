"""Bounded normalization verification; video only follows passing no-new-error screens."""

import check_partial_normalization as screen
import validate_partial_normalized_video as video

from football_vision.training.dashboard import read_json


def main():
    screen.main()
    folder = screen.experiment.OUT
    results = read_json(folder / "report.json")["results"]
    for name in ("chelsea140", "external243"):
        base, candidate = results[name]["baseline"], results[name]["arms"]["context"]
        if candidate["false_positives"] > base["false_positives"] or candidate["true_positives"] < base["true_positives"]:
            raise RuntimeError("Normalized verifier fails reviewed no-new-error screen")
    base, candidate = results["paint500"]["baseline"], results["paint500"]["arms"]["context"]
    if candidate["matches"]["unmatched_predictions"] > base["matches"]["unmatched_predictions"]:
        raise RuntimeError("Normalized verifier adds unmatched publisher predictions")
    if candidate["confusers"]["false_object_overlap_counts"].get("penalty_mark", 0) > base["confusers"]["false_object_overlap_counts"].get("penalty_mark", 0):
        raise RuntimeError("Normalized verifier adds penalty-mark mistakes")
    video.main()


if __name__ == "__main__":
    main()
