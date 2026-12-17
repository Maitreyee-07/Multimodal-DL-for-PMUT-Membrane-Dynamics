"""Run a Paper 3 experiment from any directory using its shared Python environment."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
SOURCE = Path.home() / "Documents" / "PMUT - MEMS Project"
DEFAULT_SOURCE = PROJECT if (PROJECT / "Dataset").is_dir() else SOURCE


def setup_environment(env_dir):
    python = env_dir / "bin" / "python"
    if not python.is_file():
        bundled = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
        python312 = shutil.which("python3.12") or (bundled if bundled.is_file() else None)
        if not python312:
            raise RuntimeError("Install Python 3.12, then run setup again.")
        subprocess.run([python312, "-m", "venv", env_dir], check=True)
    subprocess.run(
        [python, "-m", "pip", "install", "-r", PROJECT / "requirements-paper3.txt"], check=True
    )
    print(f"Python environment ready at {env_dir}")


def experiment_command(args, source, output):
    dataset3 = source / "Dataset/Electrical_Dataset/Dataset_3_Processed"
    if args.experiment in ("3", "4"):
        experiment = PROJECT / f"Experiment_{args.experiment}"
        if not any(dataset3.glob("*.xlsx")):
            raise FileNotFoundError(f"Dataset 3 workbooks are missing from {dataset3}")
        return experiment, [
            experiment / f"run_experiment_{args.experiment}.py",
            "--data-dir", dataset3, "--output-dir", output,
        ]
    if args.experiment == "5":
        experiment = source / "Experiment_5"
        prepared = experiment / "Output/idea_pipeline"
        for voltage in range(1, 11):
            for suffix in ("phase_h3_stride8", "electrical"):
                path = prepared / f"M1_{voltage}V_{suffix}.npz"
                if not path.is_file():
                    raise FileNotFoundError(f"Prepared M1 input is missing: {path}")
        return experiment, [
            "-m", "pmut_dhm", "train-phase", "--artifacts", prepared, "--output", output,
            "--device", "cpu", "--harmonics", "3", "--stride", "8", "--seed", "17",
            "--autoencoder-epochs", "100", "--diffusion-epochs", "160",
            "--batch-size", "2", "--sample-steps", "50",
        ]
    experiment = PROJECT / "Experiment_6"
    saved = source / "Experiment_6/Output/all_modes_full_seed29"
    manifest = source / "Experiment_6/Data/phase_only_registered_v1/experiment6_manifest.json"
    split = saved / "split.json"
    for path in (manifest, split):
        if not path.is_file():
            raise FileNotFoundError(f"Required Experiment 6 input is missing: {path}")
    if args.experiment == "6-verify":
        return experiment, [
            "-m", "virtual_microscope", "rescore", "--manifest", manifest,
            "--run-dir", saved, "--output-dir", output,
        ]
    command = [
        "-m", "virtual_microscope", "train", "--manifest", manifest, "--split", split,
        "--mode", "all", "--seed", "29", "--device", "cpu", "--phase-encoding", "sincos",
        "--stage1-epochs", "250", "--stage2-epochs", "400",
        "--feature-set", args.feature_set, "--training-variant", args.training_variant,
        "--output-dir", output,
    ]
    if (args.feature_set, args.training_variant) != ("full", "two_stage"):
        command.extend(("--no-baselines", "--no-plots"))
    return experiment, command


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def result_summary(experiment, output):
    if experiment == "3":
        rows = read_csv(output / "extrapolation_metrics.csv")
        best = min(rows, key=lambda row: float(row["RMSE (mV)"]))
        return [
            "Electrical amplitude prediction at 9–10 V",
            f"Lowest test RMSE: {best['RMSE (mV)']} mV ({best['Model']})",
            "All model scores: results/extrapolation_metrics.csv",
        ]
    if experiment == "4":
        rows = read_csv(output / "test5_forecasting_metrics.csv")
        lines = ["Forecasting the last 30 seconds from the first 30 seconds"]
        for field, label in (("Mean", "mean amplitude"), ("Std", "amplitude variability")):
            column = f"{field}_RMSE (mV)"
            best = min(rows, key=lambda row: float(row[column]))
            lines.append(f"Lowest {label} RMSE: {best[column]} mV ({best['Model']})")
        return lines + ["Other diagnostics: results/experiment_4_summary.txt"]
    if experiment == "6-verify":
        rows = read_csv(output / "pooled_metrics.csv")
        field = "measured_dynamic_circular_rmse_rad"
        test_rows = sorted(
            (row for row in rows if row["split"] == "test"), key=lambda row: float(row[field])
        )
        return ["Verified historical five-mode test scores", *(
            f"{row['model']}: {float(row[field]):.4f} rad" for row in test_rows
        ), "All scores: results/pooled_metrics.csv"]

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    test = metrics["aggregate_metrics"]["test"]
    if experiment == "5":
        field = "measured_cycle_circular_rmse_rad"
        conditions = ", ".join(metrics["split"]["test"])
        return [
            f"M1 pilot at {conditions} (mean of the condition RMSEs)",
            f"Ridge: {test['ridge'][field]:.4f} rad",
            f"Latent diffusion: {test['latent_diffusion'][field]:.4f} rad",
            f"Autoencoder reconstruction with optical inputs: {test['autoencoder'][field]:.4f} rad",
            "Full scores: results/metrics.json",
        ]
    field = "measured_dynamic_circular_rmse_rad"
    return [
        "Five-mode held-out full-cycle circular RMSE",
        f"{metrics['config']['training_variant']} / {metrics['config']['feature_set']}: {test[field]:.4f} rad",
        *(f"{name}: {entry['aggregate_metrics']['test'][field]:.4f} rad"
          for name, entry in metrics.get("baselines", {}).items()),
        "Pooled, per-mode, and per-condition scores: results/metrics.json",
    ]


def run_experiment(args, source, python):
    label = f"experiment_{args.experiment.replace('-', '_')}"
    if args.experiment == "6":
        label += f"_{args.feature_set}_{args.training_variant}"
    runs = PROJECT / "Paper3_Results"
    folder = runs / label / datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    output = folder / "results"
    working_dir, command = experiment_command(args, source, output)
    folder.mkdir(parents=True, exist_ok=False)
    cache = runs / ".matplotlib-cache"
    cache.mkdir(exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(cache), PYTHONDONTWRITEBYTECODE="1")
    log = folder / "run.log"
    print(f"Data folder: {source}\nRun folder: {folder}\n", flush=True)
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
        [python, "-u", *command], cwd=working_dir, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    ) as process:
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"Experiment stopped. See {log}")
    summary = "\n".join([*result_summary(args.experiment, output), f"Run folder: {folder}", ""])
    (folder / "summary.txt").write_text(summary, encoding="utf-8")
    print(f"\n{summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("setup", "3", "4", "5", "6-verify", "6"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--feature-set", choices=("full", "electrical", "voltage_frequency"))
    parser.add_argument("--training-variant", choices=("two_stage", "direct", "no_cross_modal"))
    args = parser.parse_args()
    if args.experiment != "6" and (args.feature_set or args.training_variant):
        parser.error("The feature set and training variant apply only to Experiment 6.")
    args.feature_set = args.feature_set or "full"
    args.training_variant = args.training_variant or "two_stage"
    source = args.data_root.expanduser().resolve()
    if not (source / "Dataset").is_dir():
        parser.error(f"Expected a Dataset folder under {source}. Use --data-root if it moved.")
    env_dir = source / ".venv-paper3"
    try:
        if args.experiment == "setup":
            setup_environment(env_dir)
        else:
            python = env_dir / "bin" / "python"
            if not python.is_file():
                raise FileNotFoundError(f"Run python3 {Path(__file__).name} setup first.")
            run_experiment(args, source, python)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
