# Football Vision Analyzer

Can a tracker follow the same footballer through a crowded penalty area while the camera pans and zooms? This Python research project studies that problem using single-camera video. It combines RF-DETR detection, camera motion estimation, visual re-identification and trajectory matching. It also includes local tools for reviewing annotations, training runs and pitch replays.

![Synthetic sequence showing ID 42 corrected to ID 9 at frame 7](examples/identity.svg)

## Try the identity repair

Use Python 3.12 in a virtual environment. From the repository root, run

```bash
python -m pip install -e ".[dev]"
python examples/identity_demo.py
python scripts/check_tracking.py
```

The [demo](examples/identity_demo.py) feeds synthetic observations into the [actual repair algorithm](src/football_vision/tracking/temporary_identity.py). It runs twice. With matching visual features, the tracker restores ID 9. With different features at the same position, it keeps ID 42. The boxes stay fixed in both runs. No GPU, footage or weights are needed.

The [tracking checks](scripts/check_tracking.py) run the demo, CPU tests and the benchmark summary. These passed locally in a clean Python 3.12 environment. The initial [hosted workflow](.github/workflows/tracking.yml) was blocked before a runner started.

## How the tracker works

1. **Find players.** Run [RF-DETR](src/football_vision/detection/rfdetr.py) on the broadcast frame and overlapping crops to pick up small, distant players.
2. **Follow motion.** Estimate [camera movement](src/football_vision/tracking/pan_repair.py) before comparing player positions across gaps.
3. **Resolve identities.** Compare [appearance on both sides of a gap](src/football_vision/tracking/visual_identity.py), solve a [global assignment](src/football_vision/tracking/global_identity.py), and revisit [multi-player crossings](src/football_vision/tracking/temporal_crossing.py).
4. **Filter doubtful detections.** Use [box geometry and appearance](src/football_vision/tracking/precision_v44.py) plus [kit and position evidence](experiments/v46/filter46.py) to identify duplicate crops, officials and potential goalkeepers.
5. **Audit each change.** Compare per-frame assignments and track links against the baseline. A lower switch count can hide a lost detection.

## Latest results on ten matches

The [v63 study](benchmarks/tracking-v63.md) covers 14 broadcast excerpts. The [offline repair stage](src/football_vision/tracking/return_repair.py) separates mixed identities at the frame edge, reconnects returning players and combines overlapping detections.

| Development run | Precision | Recall | ID switches | Identity conflicts |
| --- | ---: | ---: | ---: | ---: |
| v62 | 98.343% | 95.637% | 65 | 39 |
| v63 | 98.354% | 95.637% | 57 | 37 |

SoccerNet 147 accounted for six fewer switches and SoccerNet 052 for two. No excerpt lost precision or recall. All ten matches informed development. An independent eleventh match is still needed to evaluate generalization. [Per-stage results](benchmarks/tracking-v63.csv)

## Earlier results on seven matches

The [v56 crossing study](benchmarks/tracking-v56.md) covers 6,400 frames from 11 broadcast excerpts. The [new tracker](src/football_vision/tracking/detector_first.py) starts from fine-tuned RF-DETR Large detections. The [offline repair stage](src/football_vision/tracking/crossing_sequence.py) follows movement and appearance through crossings.

| Development run | Precision | Recall | ID switches | Identity conflicts |
| --- | ---: | ---: | ---: | ---: |
| v54 reference | 96.04% | 94.73% | 325 | 100 |
| v55 verified | 98.04% | 96.00% | 252 | 50 |
| v56 crossing repair | 98.04% | 96.00% | 234 | 34 |

Six fixtures reached 95% precision. SoccerNet 033 reached 90.48%. The repair removed 16 of the 43 conflicts introduced since v54 and left 27 unresolved. The same excerpts informed the decision rules. [See the per-excerpt results](benchmarks/tracking-v56.csv).

## Earlier held-out evaluation

| Evaluation | Precision | Recall | ID switches |
| --- | ---: | ---: | ---: |
| Five development matches · v44 | 94.61% | 97.71% | 216 |
| Five development matches · v46 cross-validation | 96.41% | 97.71% | 216 |
| Sixth match · v44 | 76.51% | 87.12% | 44 |
| Sixth match · frozen v46 | 77.09% | 87.10% | 42 |

On nine development excerpts, v46 removed **1,275 false positives** without changing a matched player assignment. Each new classifier was trained on the other four fixtures. The decision rules were tuned across the five fixtures.

The separate 30-second SoccerNet excerpt exposed a failure. Of 1,748 remaining false positives, 954 overlapped a referee. Removing one correct goalkeeper detection also eliminated two counted ID switches. The run failed the 95% precision and no-recall-loss criteria. The next research question is how to distinguish officials from goalkeepers across unfamiliar kits.

[Read the evaluation notes](benchmarks/README.md) · [Development results](benchmarks/precision-v46.csv) · [Sixth-match results](benchmarks/sixth-match-v46.csv)

## Repository guide

| Path | Contents |
| --- | --- |
| [src/football_vision](src/football_vision) | Video ingestion, detection, tracking, calibration, evaluation and training |
| [frontend](frontend) | Browser interfaces for ball review, annotation, training and pitch replay |
| [configs](configs) | Pipeline presets and experiment settings |
| [experiments/v46](experiments/v46) | Hard-negative training, role filtering and regression checks |
| [experiments/v47](experiments/v47) | Sixth-match evaluation of the frozen v46 model |
| [scripts](scripts) | Research drivers, dataset preparation, replay and diagnostic tools |
| [tests](tests) | Unit, integration and tracking regression tests |

The command-line pipeline and the offline research experiments have separate entry points. The demo and CI run on CPU. Full training and broadcast evaluation require additional dependencies, licensed footage, checkpoints and intermediate files. The repository excludes those assets, local credentials and private research notes. Historical scripts assume a research workspace and may need paths or external tools configured. See the [reproduction boundaries](benchmarks/README.md).

