# Auditable electrical-to-phase benchmark

Experiment 6 now supports standalone electrical inference, manifest-based loading,
input ablations, baseline comparisons, group-safe cross-validation, and masked
training/evaluation. The decoder still predicts `2H x 100 x 100` coefficient maps;
the current five-mode dataset is registered to a declared reference on the existing
pixel grid. No lateral micrometre-per-pixel calibration or membrane mask is assumed.

## Commands

Run from `Experiment_6`, using an environment with `requirements.txt` installed.
The existing workspace interpreter is `../Experiment_5/.venv-new/Scripts/python.exe`.
Use a fresh output directory for each run; existing results are never overwritten.
Training can reuse an output directory containing only empty subdirectories from
a failed startup. Data validation runs before output folders are created.

```powershell
# Prepared real dataset: 50 conditions, M1-M5, 1-10 V, phase only.
$manifest = "Data\phase_only_registered_v1\experiment6_manifest.json"

# Fast pipeline check only (one epoch is not a scientific result).
..\Experiment_5\.venv-new\Scripts\python.exe -m virtual_microscope train `
  --manifest $manifest --mode all --feature-set full `
  --stage1-epochs 1 --stage2-epochs 1 --patience 1 --no-plots `
  --device cpu --output-dir Output\all_modes_smoke_v2

# Full joint five-mode model. The four baselines are included automatically.
..\Experiment_5\.venv-new\Scripts\python.exe -m virtual_microscope train `
  --manifest $manifest --mode all --feature-set full --phase-encoding sincos `
  --seed 29 --device cpu --output-dir Output\all_modes_full_seed29

# Full leave-one-voltage-out ablation: 10 folds x 4 input sets x 3 seeds.
..\Experiment_5\.venv-new\Scripts\python.exe -m virtual_microscope cross-validate `
  --manifest $manifest --mode all --strategy voltage `
  --feature-sets voltage_frequency xy summaries full --seeds 17 29 43 `
  --phase-encoding sincos --device cpu `
  --output-dir Output\all_modes_loov_ablation_v1

# Faster first LOOV pass before the complete ablation.
..\Experiment_5\.venv-new\Scripts\python.exe -m virtual_microscope cross-validate `
  --manifest $manifest --mode all --strategy voltage `
  --feature-sets voltage_frequency full --seeds 29 `
  --stage1-epochs 80 --stage2-epochs 120 --device cpu `
  --output-dir Output\all_modes_loov_quick_v1

# Existing M1 artifact discovery and historical split remain supported.
python -m virtual_microscope train --output-dir Output/m1_benchmark_v2 --no-plots

# Train one mode from a shared manifest, with an explicit acquisition split.
python -m virtual_microscope train --manifest acquisitions.json --mode M2 --split m2_split.json --output-dir Output/m2_full --feature-set full

# Repeat the identical split with a different neural input set.
python -m virtual_microscope train --manifest acquisitions.json --mode M2 --split m2_split.json --output-dir Output/m2_xy --feature-set xy

# Leave one voltage out, with a fixed inner validation voltage and three seeds.
python -m virtual_microscope cross-validate --manifest acquisitions.json --mode M1 --output-dir Output/m1_cv --seeds 17 29 43

# Hold contiguous frequency blocks out within one mode.
python -m virtual_microscope cross-validate --manifest acquisitions.json --mode M2 --strategy frequency --blocks 4 --output-dir Output/m2_frequency_cv

# Inference opens only the checkpoint and electrical artifact.
python -m virtual_microscope predict --checkpoint Output/m2_full/virtual_microscope.pt --electrical M2_new_electrical.npz --mode M2 --preprocessing-version phase_v2 --voltage-convention Vpp --angles-deg 0 90 180 270 --output Output/m2_prediction.npz

# Optional periodic electrical-phase feature; requires a newly trained model.
python -m virtual_microscope train --manifest acquisitions.json --mode M1 --phase-encoding sincos --output-dir Output/m1_sincos

python -m unittest discover -s tests -v
```

`train` includes four baselines by default (`--no-baselines` disables them).
`cross-validate` defaults to all four neural input sets and three seeds: ten
voltages therefore mean 120 two-stage neural fits, plus baselines. Use
`--feature-sets full --seeds 29` for an initial smaller benchmark. Epoch controls
are available for smoke tests; short smoke runs are not scientific benchmarks.

`--mode all` requires a manifest and trains a joint model, with per-mode results.
Every selected mode must have training and validation conditions. Benchmark modes
separately first; no performance on an unseen mode is implied. Blocked-frequency
CV requires one selected mode and at least three frequency blocks. Keep voltage
fixed in the source selection when testing frequency response at constant voltage.

## Manifest format

`examples/acquisitions.example.json` shows one row. Add all acquisitions; IDs must
be unique. Paths are relative to the manifest. The file has `schema_version: 1`
and an `acquisitions` list with these fields:

| Field | Meaning |
|---|---|
| `condition_id` | Unique acquisition ID, including session/repetition suffix when needed |
| `group_id` | Shared identity for repeats that must never cross split boundaries |
| `mode` | `M1`, `M2`, etc. |
| `device_id`, `session_id`, `repetition_id` | Acquisition provenance |
| `voltage_v`, `voltage_convention` | Numeric label and declared convention such as Vpp |
| `drive_frequency_hz` | Confirmed drive frequency, checked against electrical metadata |
| `preprocessing_version` | Explicit version; mixed versions are rejected |
| `electrical_path`, `phase_path` | Prepared NPZ files |
| `physical_mask`, `optical_mask` | Optional independent mask specifications |

Manifest rows are the pairing authority when a phase artifact lacks condition
metadata. When phase files contain voltage/frequency fields, those are checked
too. The loader cannot independently establish that historical measurements were
synchronised. Record acquisition evidence outside the NPZ where necessary.

Required electrical NPZ arrays are `sweep_xy` (`repeat x 2 x 512`),
`summary_names`, `summary_features`, `voltage_v`, `drive_frequency_hz` and
`detuning_hz` (512 strictly increasing offsets in Hz). The repeats are averaged.
Missing/non-finite features and incompatible grids within a mode are rejected.
Legacy discovery permits an absent grid but records that limitation in the
checkpoint; strict manifest loading requires the grid.

Required phase NPZ arrays are `coefficients` (`2H x 100 x 100`), `dc`
(`100 x 100`), `cycle` (`P x 100 x 100`) and `phase_positions_rad` (`P`).
All selected records must have compatible shapes. The current prepared dataset
uses integer translation estimated from wrap-safe DC-phase gradients, with
`M1_1V` as the common reference. Transform, similarity, border handling, and the
absence of lateral scale calibration are recorded in each phase NPZ and in
`quality_control.json`. Registration is not inferred merely from matching shapes.

An explicit split JSON contains exactly `train`, `validation`, and `test` lists
of acquisition IDs. Every selected acquisition must occur exactly once. In
addition to shared `group_id`, matching device/session/mode/voltage/frequency
records cannot cross splits. New default splits hold the highest voltage out for
testing and the next highest for validation, grouping all records at those voltages.
The original ten-condition M1 split is retained for legacy comparisons.

## Input sets and baselines

| Neural feature set | Active input |
|---|---|
| `full` | X/Y sweep plus all 11 metadata scalars |
| `xy` | X/Y sweep only |
| `summaries` | All 11 scalars, including voltage and drive frequency |
| `voltage_frequency` | Voltage and drive frequency only |

Excluded channels are replaced with constants inside the encoder, so their
values cannot affect prediction. The architecture is held constant for comparison;
these ablations are not parameter-count-matched to the simple baselines.

The eleven scalar fields, in order, are voltage, drive frequency, drive-point X,
Y, magnitude, phase, peak frequency, peak magnitude, apparent Q, drive-magnitude
repeat SD, and peak-frequency repeat SD. `sincos` replaces raw electrical phase
with sine and cosine in the neural encoder (12 effective metadata features).
It does not change source phase interpolation or the baseline feature definition.
Models trained with raw phase keep the original 11-feature architecture.

Baselines are fitted separately per mode:

- `voltage_template`: least-squares harmonic template multiplied by voltage,
  with a zero intercept.
- `electrical_template`: the same fit using measured drive-point magnitude.
- `voltage_frequency`: ridge regression from voltage and drive frequency.
- `summaries`: ridge regression from the complete eleven-scalar vector.

Ridge regularisation is selected from 0.01, 0.1, 1, 10 and 100 using validation
dynamic circular RMSE. Templates, feature scaling and coefficients use training
data only. Masked fits use valid training samples at each pixel. Pixels with no
training support receive zero predictions and remain in evaluation; support counts
are saved. Baseline files contain weights, feature statistics and support masks.

## Masks

Supply binary NPY masks matching the processed map shape:

```json
"physical_mask": {
  "path": "masks/device1_membrane.npy",
  "provenance": "Square membrane traced from registered reference image",
  "scope": "fixed_reference"
},
"optical_mask": {
  "path": "masks/acquisition_valid.npy",
  "provenance": "Optical reconstruction validity; used only for supervision/evaluation",
  "scope": "evaluation_only"
}
```

The physical mask must be fixed within each device/session. A physical mask may
instead declare `scope: training_calibration` and `calibration_ids`; all listed
IDs must belong to the current training split. This check also applies to optical
masks declaring training calibration. A training-derived mask may therefore need
to be rebuilt per CV fold; the runner rejects leakage rather than silently using it.
Acquisition-specific optical masks are permitted for target quality assessment.
Neither mask is an inference input. Dynamic-response masks are not constructed here.

Training and evaluation use the intersection of physical and optical masks.
Without masks, the region is explicitly recorded as `full_field`. Target
normalisation uses retained training pixels only. Both DHM encoder targets and
predicted maps used for cross-modal losses are masked. Gradient losses include
an edge only when both adjacent pixels are valid. Figures hide excluded pixels.

## Validation and outputs

Each outer voltage/frequency fold holds out a full level/block. The next
level/block cyclically becomes a fixed inner validation set; the remaining levels
train the model. This is an outer CV benchmark with inner holdout selection,
not an exhaustive nested hyperparameter search. Folds do not change between seeds
or input sets. Do not select the winning model configuration on these test scores
and then describe the same scores as an untouched final test.

Each neural run saves checkpoint, normalization, split, source hashes,
configuration, environment versions, training history, held-out predictions,
per-condition/per-mode/pooled metrics and a report. M1 retains the filename
`virtual_microscope_m1.pt`; other selections use `virtual_microscope.pt`.
Outputs are dynamic phase in radians, with no predicted DC/intensity/displacement.

The CV root saves `folds.json`, `held_out_metrics.csv` and `summary.json`.
The summary averages acquisitions within mode/voltage/frequency, then gives equal
weight to each operating condition per seed. Seed SD describes optimisation
variability, not measurement repeatability; it is null with one seed. Per-run
pooled metrics weight retained pixel/phase samples equally. Circular R² retains
the existing definition: circular residual SSE divided by variance of wrapped
target phase around its arithmetic mean. Undefined R² is JSON null. No bootstrap
confidence interval or repetition uncertainty estimate is invented.

Standalone inference uses training normalisation and caller-requested phase
positions (64 uniform positions by default), never measured target phase positions.
It checks mode, feature order and frequency grid. With versioned manifest runs,
the caller must supply matching preprocessing version and voltage convention.
Legacy checkpoints are supported for M1 with reduced provenance checks recorded
in the inference sidecar. Only load checkpoints you trust.

## Verification scope

Tests include group leakage, manifest validation, training-only templates and
normalisation, mask-aware losses/metrics, feature invariance, phase periodicity,
standalone inference after removing DHM files, and an outer-CV smoke run.
The real-data test class skips explicitly when its M1 artifacts are absent.
Synthetic tests verify behaviour, not experimental prediction accuracy.

The top-level `Experiment_6` source is the working copy. Its source, tests and
documentation are mirrored into `Codes/Experiment_6` for distribution. Training
outputs and environments are not mirrored.
