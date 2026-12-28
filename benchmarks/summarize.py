"""Recompute the README totals from the exported per-excerpt counts."""

import csv
from pathlib import Path


def summarize(filename, modes, expected):
    with Path(__file__).with_name(filename).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    reference = {row["clip"] for row in rows if row["mode"] == "baseline"}
    assert len(reference) == expected
    for mode in modes:
        sample = [row for row in rows if row["mode"] == mode]
        assert len(sample) == expected and {row["clip"] for row in sample} == reference
        tp, fp, fn, switches = (
            sum(int(row[key]) for row in sample) for key in ("CLR_TP", "CLR_FP", "CLR_FN", "IDSW")
        )
        print(
            f"{filename} {mode:9}  precision {tp / (tp + fp):.2%}  recall {tp / (tp + fn):.2%}  switches {switches}"
        )


if __name__ == "__main__":
    summarize("precision-v46.csv", ("baseline", "crossfit", "refit"), 9)
    summarize("sixth-match-v46.csv", ("baseline", "v46"), 1)
