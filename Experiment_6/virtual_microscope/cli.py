"""Command-line interface for Experiment 6."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from .models import FEATURE_SETS
from .training import TRAINING_VARIANTS, TrainingConfig, train_virtual_microscope


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and benchmark the electrical-to-DHM virtual microscope"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Train, evaluate, and create comparison plots")
    train.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../Experiment_5/Output/idea_pipeline"),
        help="Directory containing paired electrical and phase NPZ artifacts (legacy discovery)",
    )
    train.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Output/m1_two_stage_v1"),
    )
    train.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    train.add_argument("--stage1-epochs", type=int, default=None)
    train.add_argument("--stage2-epochs", type=int, default=None)
    train.add_argument("--patience", type=int, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--mode", default="M1", help="Mode name, or all when using a manifest")
    train.add_argument("--manifest", type=Path)
    train.add_argument("--split", type=Path, help="JSON with train/validation/test acquisition IDs")
    train.add_argument("--feature-set", choices=FEATURE_SETS, default="full")
    train.add_argument("--phase-encoding", choices=("raw", "sincos"), default="raw")
    train.add_argument("--training-variant", choices=TRAINING_VARIANTS, default="two_stage")
    train.add_argument("--no-baselines", action="store_true")
    train.add_argument(
        "--no-plots", action="store_true", help="Skip matplotlib comparison figures"
    )

    plot = subparsers.add_parser("plot", help="Regenerate side-by-side plots from predictions")
    plot.add_argument("--run-dir", type=Path, default=Path("Output/m1_two_stage_v1"))

    score = subparsers.add_parser("rescore", help="Verify held-out metrics from saved predictions")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)

    predict = subparsers.add_parser("predict", help="Predict dynamic phase using electrical data only")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--electrical", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--mode", default="M1")
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    predict.add_argument("--phase-count", type=int, default=64)
    predict.add_argument("--angles-deg", type=float, nargs="+")
    predict.add_argument("--preprocessing-version")
    predict.add_argument("--voltage-convention")

    cv = subparsers.add_parser("cross-validate", help="Group-safe voltage or blocked-frequency benchmark")
    cv.add_argument("--data-dir", type=Path, default=Path("../Experiment_5/Output/idea_pipeline"))
    cv.add_argument("--output-dir", type=Path, required=True)
    cv.add_argument("--manifest", type=Path)
    cv.add_argument("--mode", default="M1")
    cv.add_argument("--strategy", choices=("voltage", "frequency"), default="voltage")
    cv.add_argument("--blocks", type=int, default=3)
    cv.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    cv.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, default=["voltage_frequency", "xy", "summaries", "full"])
    cv.add_argument("--stage1-epochs", type=int, default=250)
    cv.add_argument("--stage2-epochs", type=int, default=400)
    cv.add_argument("--phase-encoding", choices=("raw", "sincos"), default="raw")
    cv.add_argument("--training-variant", choices=TRAINING_VARIANTS, default="two_stage")
    cv.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    arguments = _parser().parse_args(argv)
    if arguments.command == "rescore":
        from .rescore import rescore_saved_run

        rescore_saved_run(arguments.run_dir, arguments.manifest, arguments.output_dir)
        return
    if arguments.command == "predict":
        from .inference import predict_electrical
        if arguments.phase_count < 1:
            raise ValueError("phase-count must be positive")
        theta = np.deg2rad(arguments.angles_deg) if arguments.angles_deg else np.linspace(0, 2 * np.pi, arguments.phase_count, endpoint=False)
        print(predict_electrical(arguments.checkpoint, arguments.electrical, arguments.output,
            mode=arguments.mode, phase_positions=theta, device=arguments.device,
            preprocessing_version=arguments.preprocessing_version, voltage_convention=arguments.voltage_convention))
        return
    if arguments.command == "cross-validate":
        from .benchmark import cross_validate
        cross_validate(arguments.data_dir, arguments.output_dir, manifest=arguments.manifest,
            mode=arguments.mode, strategy=arguments.strategy, blocks=arguments.blocks,
            seeds=arguments.seeds, feature_sets=arguments.feature_sets, device=arguments.device,
            config=TrainingConfig(stage1_epochs=arguments.stage1_epochs, stage2_epochs=arguments.stage2_epochs,
                                  phase_encoding=arguments.phase_encoding,
                                  training_variant=arguments.training_variant))
        return
    if arguments.command == "plot":
        from .visualization import generate_all_comparisons

        for path in generate_all_comparisons(arguments.run_dir):
            print(path)
        return

    config = TrainingConfig()
    updates = {
        name: value
        for name, value in {
            "stage1_epochs": arguments.stage1_epochs,
            "stage2_epochs": arguments.stage2_epochs,
            "early_stopping_patience": arguments.patience,
            "seed": arguments.seed,
            "feature_set": arguments.feature_set,
            "phase_encoding": arguments.phase_encoding,
            "training_variant": arguments.training_variant,
        }.items()
        if value is not None
    }
    if updates:
        config = replace(config, **updates)
    train_virtual_microscope(
        arguments.data_dir,
        arguments.output_dir,
        config=config,
        device_name=arguments.device,
        create_plots=not arguments.no_plots,
        mode=arguments.mode,
        manifest=arguments.manifest,
        split_override=json.loads(arguments.split.read_text(encoding="utf-8")) if arguments.split else None,
        include_baselines=not arguments.no_baselines,
    )
