# v63 football tracking review

14 broadcast excerpts from 10 matches. Each pair compares v62 with v63. Precision and recall pool detection counts. Conflicts count changes in the labeled player assigned to one predicted ID.

| Match | Switches | Precision | Recall | Conflicts |
|---|---:|---:|---:|---:|
| Norwich | 9 to 9 | 99.328% to 99.328% | 97.765% to 97.765% | 6 to 6 |
| Bayern | 5 to 5 | 99.195% to 99.195% | 99.158% to 99.158% | 2 to 2 |
| Tottenham | 5 to 5 | 98.857% to 98.857% | 98.698% to 98.698% | 2 to 2 |
| Liverpool | 3 to 3 | 99.645% to 99.645% | 99.060% to 99.060% | 2 to 2 |
| Dortmund-Schalke | 2 to 2 | 99.649% to 99.649% | 98.716% to 98.716% | 0 to 0 |
| SoccerNet 033 | 0 to 0 | 93.542% to 93.542% | 90.952% to 90.952% | 0 to 0 |
| SoccerNet 052 | 14 to 12 | 96.189% to 96.289% | 86.299% to 86.299% | 12 to 12 |
| SoccerNet 085 | 3 to 3 | 98.917% to 98.917% | 96.812% to 96.812% | 2 to 2 |
| SoccerNet 147 | 16 to 10 | 96.575% to 96.575% | 84.079% to 84.079% | 5 to 3 |
| SoccerNet 119 | 8 to 8 | 97.947% to 97.947% | 95.188% to 95.188% | 8 to 8 |
| Original nine | 57 to 49 | 98.371% to 98.382% | 95.668% to 95.668% | 31 to 29 |
| All ten | 65 to 57 | 98.343% to 98.354% | 95.637% to 95.637% | 39 to 37 |

## Evaluation

All 6 labeled endpoint comparisons passed. No excerpt lost precision, recall, IDF1 or HOTA. No new conflict transitions or lost matches were measured. Endpoint checks cannot verify player identity throughout hidden intervals.

On 147 two edge fragments were reassigned and four returns were linked. A looser candidate introduced a wrong join and was discarded. On 052 averaging overlapping boxes removed 12 false positives. Two previously matched boxes were replaced by fused boxes for the same labeled player. All other excerpts are unchanged.

All ten matches count as development data. These thresholds were chosen after inspecting the errors. The next test should use a new independently labeled match. Precision on 033 remains 93.54%.

## Reproduction

The [per-stage CSV](tracking-v63.csv) contains counts for each excerpt. Sum true positives, false positives and false negatives before computing aggregate precision and recall. The group totals count each excerpt once.

[repair_tracks](../src/football_vision/tracking/return_repair.py) implements the offline change from v62 to v63. Its output matched the saved predictions on all 14 excerpts in the research environment. It expects v62 tracks, aligned visual and motion features and a learned projection. These inputs, footage, labels and model weights are excluded. [Synthetic tests](../tests/test_return_repair.py) exercise the rules without these assets.
