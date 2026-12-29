# Crossing repair on seven broadcast fixtures

The starting point is the verified v55 run. It generates IDs from the fine-tuned RF-DETR Large detections and checks spatial support against v54. Version 56 compares appearance and camera-compensated motion on both sides of crossings, then repairs short breaks supported by the older tracker.

Across 6,400 frames from 11 excerpts, eight crossing corrections reduced switches from 252 to 236. Two fragment joins reduced the count to 234. Total observed conflicts fell from 50 to 34. Of the 43 conflicts absent from v54, 16 were resolved and 27 remain. No additional conflicts were measured against v55.

## Results

| Fixture | Precision | Recall | Switches v55 to v56 | New conflicts vs v54, v55 to v56 |
|---|---:|---:|---:|---:|
| Norwich | 99.291% | 97.765% | 76 to 76 | 5 to 5 |
| Bayern | 98.976% | 99.158% | 43 to 39 | 8 to 4 |
| Tottenham | 98.823% | 98.698% | 39 to 37 | 3 to 1 |
| Liverpool | 99.645% | 99.060% | 26 to 18 | 8 to 0 |
| Dortmund-Schalke | 99.619% | 98.716% | 13 to 12 | 0 to 0 |
| SoccerNet 033 | 90.483% | 88.835% | 24 to 24 | 0 to 0 |
| SoccerNet 052 | 95.816% | 85.942% | 31 to 28 | 19 to 17 |
| Pooled | 98.041% | 95.998% | 252 to 234 | 43 to 27 |

The table pools detection counts before computing precision and recall. All seven matches were used during development. These results do not estimate accuracy on unseen games. The source footage comes from [SportsMOT](https://huggingface.co/datasets/MCG-NJU/SportsMOT) and [SoccerNet Game State Reconstruction](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024). The repository includes [per-excerpt metrics](tracking-v56.csv) without the licensed images or labels.

## Checks and limitations

A switch counts a labeled player moving between predicted IDs. A conflict counts a predicted ID moving between labeled players on consecutive matched observations. The audit compares frame pairs and ordered player pairs. A change in timing can count as a new event. Unmatched observations cannot be audited this way.

The detector boxes and scores are identical to the verified v55 run. Identity changes can affect CLEAR matching in a crowded frame. Two assignments changed on Liverpool and one additional observation matched. No match lost recall against v55. Norwich and Liverpool still have more switches than v54. SoccerNet 033 remains below 95% precision, and SoccerNet 052 accounts for 17 of the remaining 27 new conflicts. The original v54 baseline is preserved.

## Using the tracking stages

The [detector-first module](../src/football_vision/tracking/detector_first.py) expects time-sorted frame, left, top, right, bottom and confidence columns. The benchmark uses a confidence floor of 0.20. Each camera entry holds a half-resolution affine transform or a missing transform and an optional shot boundary flag. The appearance input has three role scores followed by a normalized embedding.

```python
from football_vision.tracking.detector_first import track, confirm, verify
from football_vision.tracking.crossing_sequence import refine

assigned = track(detections, camera, features)
confirmed = confirm(assigned, features, "confirmed")
verified = verify(reference_tracks, confirmed, 0.25)
repaired, before_joins, cuts, joins = refine(
    verified, reference_tracks, camera, visual, reid, projected
)
```

The reference input contains v54 predictions. The three appearance arrays align with the verified rows. They contain visual descriptors, normalized sports ReID embeddings and their normalized football-specific projections. Refinement uses future frames and is intended for offline analysis. The research replay needs those cached inputs or the corresponding weights. The [synthetic tests](../tests/test_detector_first.py) run without private assets via `python scripts/check_tracking.py`.
