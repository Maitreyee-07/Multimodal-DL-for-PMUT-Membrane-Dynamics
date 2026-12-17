# PMUT electrical-to-DHM pipeline

This implementation turns the idea in `spec.md` into a staged, testable pipeline. It deliberately separates data readiness from neural training because the current workspace does not contain the complete optical dataset described by the acquisition documentation.

## What is implemented

- Validated reader for the 23-byte-header DHM float32 format.
- Acquisition-level manifest and electrical/DHM pairing audit.
- Detection of `64 samples x 3 repetitions + duplicated endpoint` layouts.
- Circular repetition averaging and frame-wise common optical-phase drift correction.
- Robust DHM/electrical repetition rejection with per-repetition reason records.
- Translation registration to a declared common pixel reference without claiming a lateral physical scale.
- Harmonic target fitting and rendering for arbitrary recorded phase positions.
- Log-intensity preparation when intensity maps are supplied.
- No-actuation reference preparation as `cos(phase)`, `sin(phase)`, and `log1p(intensity)` channels.
- Processed HF2LI sweep extraction using non-redundant `x/y` quadratures, repeat uncertainty, fixed-resonance trace, and scalar resonance summaries.
- Acquisition-level train/validation/test splitting.
- Closed-form deterministic ridge baseline for small-data experiments.
- Optional PyTorch model: 1D CNN + Transformer condition encoder, metadata/reference encoders, harmonic autoencoder, cross-attended latent U-Net, and velocity-prediction diffusion.
- Acquisition-level PyTorch dataset plus separate Stage A autoencoder and Stage B diffusion training loops.
- Circular, spatial-gradient, temporal-periodicity, and harmonic-rendering loss functions.

## Environment

Create a fresh environment rather than using the checked-in legacy virtual environments:

```powershell
py -m venv .venv-new
.\.venv-new\Scripts\Activate.ps1
pip install -r requirements-core.txt
```

For neural training, also install:

```powershell
pip install -r requirements-model.txt
```

## Commands

Run the following commands from this `Experiment_5` directory:

```powershell
Set-Location Experiment_5
```

Build the acquisition-level audit:

```powershell
python -m pmut_dhm audit --output Output/idea_pipeline
```

Prepare all five modes for Experiment 6. This creates 50 paired phase/electrical
artifacts, registration and repetition-QC records, and the strict training manifest:

```powershell
python -m pmut_dhm prepare-multimode `
  --output ..\Experiment_6\Data\phase_only_registered_v1 `
  --modes M1 M2 M3 M4 M5 --harmonics 3 --stride 8 `
  --reference-condition M1_1V
```

Use a new empty output directory when rebuilding; prepared results are not overwritten.

Prepare a downsampled real DHM condition for a quick validation:

```powershell
python -m pmut_dhm prepare-dhm `
  --acquisition "../Dataset/DHM/M1_841_52kHZ/M1_10V" `
  --samples 64 --repetitions 3 --harmonics 3 --stride 8 `
  --output "Output/idea_pipeline/M1_10V_phase_h3_stride8.npz"
```

Extract matching processed electrical data using the documented mode mapping:

```powershell
python -m pmut_dhm prepare-electrical `
  --mode M1 --voltage 10 `
  --output "Output/idea_pipeline/M1_10V_electrical.npz"
```

Extract all M1 voltage conditions without repeatedly parsing the workbooks:

```powershell
python -m pmut_dhm prepare-electrical-series `
  --mode M1 --voltages 1 2 3 4 5 6 7 8 9 10 `
  --output "Output/idea_pipeline"
```

After preparing matching `M1_*V_phase_h3_stride8.npz` files, train the
acquisition-level phase-only prototype:

```powershell
python -m pmut_dhm train-phase `
  --artifacts "Output/idea_pipeline" `
  --output "Output/idea_pipeline/phase_prototype_v2" `
  --autoencoder-epochs 100 --diffusion-epochs 160 `
  --batch-size 2 --sample-steps 50 --seed 17
```

The trainer keeps complete voltage conditions in separate train, validation,
and test splits. It writes the split, training-only normalization statistics,
ridge baseline, latent-diffusion checkpoint, loss history, held-out predictions,
and physical-unit evaluation metrics to the output directory.

This is explicitly a provisional phase-only run. It assumes uniform phase
positions, uses the user-confirmed M1 frequency of 482.51 kHz, and
reuses the measured DC phase during evaluation. It is not an intensity model or
a calibrated displacement/stress result.

Run the dependency-light tests:

```powershell
python -m unittest discover -s tests -v
```

## Important current-data constraint

Dataset 1 now contains 9,650 phase maps: five modes, ten voltage conditions per
mode, and 193 stored frames per condition. M1 is recorded as the user-confirmed
482.51 kHz. M2 and M5 use symmetric extraction windows bounded by their measured
sweep coverage. M3 remains explicitly recorded as 1.8426 MHz from the current
configuration while its fixed-trace filename says 1.8462 MHz; update the
configuration and rebuild if acquisition metadata confirms the latter value.
Registration establishes a common array coordinate only. There is currently no
membrane mask, lateral pixel-size calibration, intensity target, displacement, or
stress calibration.

For the current M1 run, the prepared files and acquisition audit are in `Output/idea_pipeline/`; `run_config.json` records the actual raw-data location and frequency provenance. Use that snapshot for audit/electrical commands by placing `--config Output/idea_pipeline/run_config.json` before the subcommand. In the example `prepare-dhm` command above, replace the historical acquisition path with the current path given here.

See `docs/DHM_DATA_REQUIREMENTS.md` for the complete data contract and pairing analysis.
