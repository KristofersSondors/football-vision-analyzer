# Reading the benchmark files

## Development

[precision-v46.csv](precision-v46.csv) contains nine excerpts from five [SportsMOT](https://huggingface.co/datasets/MCG-NJU/SportsMOT) broadcasts. Group by source video before comparing fixtures. Within each group, add the counts before computing precision and recall.

- **baseline** is the v44 consensus filter.
- **crossfit** excludes the fixture from the new quality and role model fits. Prior pipeline development and rule selection used this footage.
- **refit** applies a model trained on all five fixtures back to the same footage. Its 96.61% precision is an in-sample diagnostic.

## Separate evaluation

[sixth-match-v46.csv](sixth-match-v46.csv) compares v44 against the frozen full fit on SNGS-033 from [SoccerNet Game State Reconstruction](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024). The dataset supplies player identities and roles. All 750 frames were resized from 1920 × 1080 to 1280 × 720, with boxes scaled proportionally. Both arms used identical detections. GPU memory required sequential processing of each full image and six crops.

There were 6,753 labeled player and goalkeeper observations. Referees and the ball were excluded from the target set. v46 removed 58 false positives and one true positive. Matched goalkeeper observations fell from 462 to 461 of 520. No new links or identity conflicts were found. The two fewer switches came from dropping the intervening observation. One broadcast excerpt cannot establish performance across leagues, cameras or full games. Exposure during third-party pretraining is unknown.

## Metrics

The [evaluation code](../scripts/eval_precision_v44.py) uses TrackEval CLEAR matching at an intersection-over-union threshold of 0.5. Precision is TP / (TP + FP), recall is TP / (TP + FN). IDSW counts changes in the tracker ID assigned to a ground-truth player. IDF1 measures identity consistency and HOTA combines detection and association quality.

The audit checks which labeled assignments changed, which were lost, which switches were added, and whether any new consecutive observation links or conflicting identity transitions appeared. A zero in the new-conflict column does not rule out errors inherited from the baseline.

## Reproduction boundaries

The CSV files are exported measurements. Run `python benchmarks/summarize.py` from the repository root to verify the totals without downloading footage.

For full experiments, the source includes the [training loop](../experiments/v46/fit.py), [selection rules](../experiments/v46/filter46.py) and [comparison](../experiments/v47/compare47.py). Research drivers depend on prior runs, including intermediate appearance features, camera transforms, fitted weights, annotation review decisions, archived scripts, and external TrackEval. The public export replaces local paths with `data/local` and `outputs/research`. Historical file hashes and local manifests will differ. The exact GPU runs cannot be recreated from this repository alone.

The optional training dependencies in [pyproject.toml](../pyproject.toml) cover RF-DETR and PyTorch. Individual studies also use scikit-learn, joblib and additional model-specific packages. Use datasets and weights under their respective terms. Never load an untrusted serialized checkpoint.

