# Temporal direction in multimodal self-supervised learning

Run this command from the folder with [uv](https://docs.astral.sh/uv/) installed.

```sh
uv run --python 3.11 run.py
```

The command prepares the pinned Python environment, trains the encoders, fits the probes, evaluates MotionSense and saves all three figures as PDF and PNG. It runs on CPU. The first run needs internet access for any uncached dependencies and data. No other project directory or trained checkpoint is required.

## Experiments and output

The full run writes to `results/full/`. Repeating it replaces files there. Each row reports one fit or condition. Accuracy and macro-F1 are fractions. Gain is in nats per adjacent pair.

| Output                                                | Contents                                                                                                    |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `objectives.csv`                                    | Eight objectives, projector and backbone direction accuracy, factor R², raw and normalized codes           |
| `controls.csv`                                      | Sensor placement, projector width, smaller probe samples, code norms and independent noise                  |
| `motionsense.csv`                                   | Single-view direction accuracy and joint direction, activity accuracy and macro-F1 on held-out participants |
| `markov.csv`                                        | Exact Bayes accuracy and mutual information for each view and their combination                             |
| `objectives_factors`, `normalization`, `markov` | Figures generated from the current run                                                                      |

Append `--quick` for an installation test with one seed, one participant split, smaller samples and short training schedules. Test outputs go to `results/quick/`.

Append `--figures-only` to redraw the report from the 34 fitted-model records in `figure_data.csv` and a fresh Markov enumeration. These plots go to `results/paper/`. Full runs seed model initialization explicitly, so newly fitted models can differ from those in the report.

## Code and data

- `run.py` defines the experimental comparisons and settings. Joint forward prediction and joint CPC use eight seeds. The other six objectives and paired controls use seeds 0–2.
- `simulation.py` generates Gaussian trajectories and enumerates three-state paths.
- `models.py` defines the encoders, objectives and validation-based checkpoint selection.
- `probes.py` fits the direction classifiers and factor regressions with training-only whitening.
- `motionsense.py` loads the [MotionSense dataset](https://github.com/mmalekzadeh/motion-sense) (Malekzadeh et al., 2019) and evaluates three participant splits.
- `plots.py` draws the three figures. Circles show individual fits and diamonds show means in the two Gaussian figures.
