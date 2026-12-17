# Multimodal-DL-for-PMUT-Membrane-Dynamics

This project uses electrical measurements and digital holographic microscopy
(DHM) to study the membrane dynamics of piezoelectric micromachined ultrasonic
transducers (PMUTs). The workflows cover electrical forecasting, pairing and
preprocessing electrical and DHM acquisitions, and reconstructing dynamic
optical phase over a vibration cycle.

## Repository layout

| Path | Purpose |
| --- | --- |
| [Preprocessing](Preprocessing/) and [utils](utils/) | Prepare electrical and DHM measurement files. |
| [Experiment 3](Experiment_3/) | Predict electrical amplitude at 9–10 V using measurements from 1–8 V. |
| [Experiment 4](Experiment_4/) | Evaluate electrical diagnostics and forecast the second half of a recording from the first half. |
| [Experiment 5](Experiment_5/README.md) | Prepare paired acquisitions, fit phase harmonics, and compare ridge regression with latent diffusion in the M1 pilot. |
| [Experiment 6](Experiment_6/BENCHMARK_GUIDE.md) | Reconstruct dynamic phase from electrical inputs across five resonance modes and evaluate baselines and input ablations. |

## Set up and run the tests

From the repository root, use Python 3.12 and create a virtual environment.
The commands below use a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper3.txt

(cd Experiment_5 && python -m unittest discover -s tests -v)
(cd Experiment_6 && python -m unittest discover -s tests -v)
```

The synthetic tests can run without the measured datasets.

## Run with measured data

Obtain the electrical workbooks and DHM acquisitions separately. The
[Experiment 5 data requirements](Experiment_5/docs/DHM_DATA_REQUIREMENTS.md)
describe how the inputs are paired and prepared. Experiment 6 uses paired
electrical and phase NPZ files listed in an
[acquisition manifest](Experiment_6/examples/acquisitions.example.json).

For the macOS launcher, point `--data-root` to the directory containing
`Dataset/`. The launcher creates its environment under that directory and
writes run summaries, logs, and results under `Paper3_Results/` in the checkout.

```bash
data_root="/path/to/PMUT - MEMS Project"
python3 run_paper3.py setup --data-root "$data_root"
python3 run_paper3.py 3 --data-root "$data_root"
```

See the [Paper 3 run guide](README-Paper3.md) for the remaining experiments
and the [Experiment 6 benchmark guide](Experiment_6/BENCHMARK_GUIDE.md) for
training, cross-validation, and electrical-only inference.
