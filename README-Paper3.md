# Run Paper 3 on macOS

Open Terminal in this folder. The launcher uses `.venv-paper3` alongside the
dataset and finds it without shell activation. If you already installed the
environment, start at Experiment 3.

```bash
python3 run_paper3.py setup
python3 run_paper3.py 3
python3 run_paper3.py 4
python3 run_paper3.py 5
python3 run_paper3.py 6-verify
python3 run_paper3.py 6
```

Run one line at a time. Experiment 5 reuses the prepared M1 inputs.
`6-verify` checks historical predictions from disk. `6` trains a fresh
five-mode model and fits the comparison baselines. The historical training
run took about 30 minutes.

### Where to look after a run

The launcher prints the run folder at the beginning and end. Each run has a
new folder under `Paper3_Results` with three things to look at.

- `summary.txt` has the main scores in their original units.
- `run.log` has the terminal output and any errors.
- `results/` has the complete tables, plots, predictions, and checkpoints produced by that experiment.

| Experiment | What it runs | Where to find the details |
| --- | --- | --- |
| 3 | Electrical amplitude extrapolation from 1–8 V to 9–10 V | `extrapolation_metrics.csv`, `extrapolation_predictions.csv`, and numbered plots |
| 4 | Electrical diagnostics and first-half-to-second-half forecasting | `experiment_4_summary.txt`, `test5_forecasting_metrics.csv`, and per-recording predictions |
| 5 | M1 ridge and diffusion pilot at held-out 4 V and 10 V | `metrics.json` and the model outputs |
| 6-verify | Rescore the historical five-mode benchmark | `pooled_metrics.csv` and `condition_metrics.csv` |
| 6 | Five-mode spatial reconstruction on the saved split | `metrics.json`, `TRAINING_REPORT.md`, and held-out prediction plots |

### Experiment 6 comparisons

After the full model finishes, run the input and training comparisons one at a time.

```bash
python3 run_paper3.py 6 --feature-set voltage_frequency
python3 run_paper3.py 6 --feature-set electrical
python3 run_paper3.py 6 --training-variant direct
python3 run_paper3.py 6 --training-variant no_cross_modal
```

All variants use the same saved split and seed. Compare the pooled test
`measured_dynamic_circular_rmse_rad` in each run's `metrics.json`. The
Experiment 5 pilot averages its two condition errors and is reported separately.

If you move the dataset, pass `--data-root "/path/to/PMUT - MEMS Project"`
to point the launcher to its new parent folder.
