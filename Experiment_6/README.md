# Experiment 6 — Five-Mode Electrical-to-Phase Virtual Microscope

The extended workflow now supports additional modes through acquisition manifests,
electrical-only `predict`, feature ablations, template/ridge baselines,
leave-one-voltage-out and blocked-frequency benchmarks, and explicit masks.
See [BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md) for commands, manifest format and validation limits.
The original M1 experiment and its historical results are described below.

This folder implements the two-stage idea in
`../Experiment_5/VIRTUAL_MICROSCOPE_TWO_STAGE_IDEA.md`.

The prepared dataset now contains M1-M5 at 1-10 V. One complete voltage
acquisition is one sample; the 193 stored phase frames are never split into
independent samples. Training targets are phase only. No intensity output is built.

## What is implemented

1. A small 1D electrical encoder for the processed `X/Y` sweep and measured metadata.
2. A small 2D DHM encoder for the complete `H=3` phase-harmonic target.
3. Stage 1 cross-modal alignment with DHM autoencoder reconstruction.
4. Stage 2 electrical-to-phase reconstruction with the Virtual Microscope Consistency Loss.
5. Acquisition-level train/validation/test splitting and training-only normalization.
6. RMSE and R² metrics for harmonic coefficients and reconstructed dynamic phase cycles.
7. Saved ground-truth/prediction arrays and side-by-side comparison figures.
8. Translation registration to the `M1_1V` pixel grid, with no lateral scale claim.
9. Repetition acceptance/rejection records for DHM and electrical measurements.
10. Leave-one-voltage-out evaluation, multiple seeds, four input ablations, and four baselines.

The first model predicts six `100 x 100` maps:

```text
C1, S1, C2, S2, C3, S3
```

These maps generate the complete dynamic phase cycle at any requested vibration angle.

## Environment

From this folder, create an environment and install the requirements:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The prepared five-mode artifacts and manifest are in
`Data/phase_only_registered_v1`. Experiment 6 does not import Experiment 5 code.

For the current workspace, the existing model environment can reproduce the run without creating another environment:

```powershell
..\Experiment_5\.venv-new\Scripts\python.exe -m unittest discover -s tests -v
..\Experiment_5\.venv-new\Scripts\python.exe -m virtual_microscope train `
  --manifest Data\phase_only_registered_v1\experiment6_manifest.json `
  --mode all --feature-set full --phase-encoding sincos `
  --output-dir Output\all_modes_full_seed29 --seed 29 --device cpu
```

## Run tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Train and evaluate

```powershell
.venv\Scripts\python.exe -m virtual_microscope train `
  --manifest Data\phase_only_registered_v1\experiment6_manifest.json `
  --mode all --feature-set full --phase-encoding sincos `
  --output-dir Output\all_modes_full_seed29
```

For the main reported comparison, use the leave-one-voltage-out command in
`BENCHMARK_GUIDE.md`. Every fold holds one complete voltage out across all five
modes and uses a different voltage for inner validation. The same folds are used
for every feature set and seed.

## Main outputs

```text
Output/m1_two_stage_v1/
├── virtual_microscope_m1.pt
├── normalization.json
├── split.json
├── training_history.json
├── metrics.json
├── TRAINING_REPORT.md
├── held_out_phase_comparisons.png
├── predictions/
│   ├── M1_1V_prediction.npz
│   ├── M1_4V_prediction.npz
│   ├── M1_7V_prediction.npz
│   └── M1_10V_prediction.npz
└── comparisons/
    └── original/predicted/error figures for each held-out condition
```

Every comparison figure places the original measured dynamic DHM phase map directly beside the predicted phase map. The titles include the displayed map's circular RMSE and R².

## Metric interpretation

- `coefficient_rmse_rad` and `coefficient_r2` evaluate the predicted harmonic maps.
- `measured_dynamic_circular_rmse_rad` evaluates the rendered prediction against the measured DHM dynamic cycle while respecting phase wrapping.
- `measured_dynamic_circular_r2` is R² with circular residuals. A negative value means the prediction is worse than the held-out target-mean reference.

This is a feasibility experiment. Ten independent M1 voltage conditions are not enough to claim generalization to new devices, modes, or frequency sweeps.

## Historical M1 trained result

The checked run selected Stage 1 epoch 31 and Stage 2 epoch 171 using validation loss. Training took about 166 seconds on CPU.

| Split | Dynamic phase circular RMSE | Dynamic phase R² |
|---|---:|---:|
| Train | 0.4981 rad | 0.8456 |
| Validation | 0.4500 rad | 0.8224 |
| Test | 0.7243 rad | 0.7242 |

Detailed aggregate and per-condition results are in `Output/m1_two_stage_v1/TRAINING_REPORT.md` and `metrics.json`.
