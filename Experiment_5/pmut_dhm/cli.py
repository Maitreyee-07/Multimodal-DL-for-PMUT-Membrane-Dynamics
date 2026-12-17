"""Command-line entry points for the staged implementation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .electrical import (
    load_electrical_condition,
    load_electrical_conditions,
    save_electrical_condition,
)
from .manifest import (
    build_manifest,
    load_config,
    write_manifest,
    write_readiness_report,
)
from .models import TORCH_AVAILABLE
from .preprocessing import (
    prepare_phase_acquisition,
    prepare_reference_maps,
    save_prepared_maps,
    save_reference_maps,
)


def _roi(value: str | None):
    if value is None:
        return None
    try:
        y_token, x_token = value.split(",")
        y0, y1 = (int(part) for part in y_token.split(":"))
        x0, x1 = (int(part) for part in x_token.split(":"))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("ROI must be y0:y1,x0:x1") from exc
    if y1 <= y0 or x1 <= x0:
        raise argparse.ArgumentTypeError("ROI upper bounds must exceed lower bounds")
    return slice(y0, y1), slice(x0, x1)


def command_audit(args) -> None:
    records = build_manifest(args.config)
    json_path, csv_path = write_manifest(records, args.output)
    report_path = write_readiness_report(records, Path(args.output) / "dataset_readiness.md")
    print(
        json.dumps(
            {
                "conditions": len(records),
                "phase_baseline_ready": sum(r.usable_for_phase_baseline for r in records),
                "phase_intensity_ready": sum(r.usable_for_phase_intensity_model for r in records),
                "manifest_json": str(json_path),
                "manifest_csv": str(csv_path),
                "report": str(report_path),
            },
            indent=2,
        )
    )


def command_prepare_dhm(args) -> None:
    prepared = prepare_phase_acquisition(
        args.acquisition,
        samples_per_period=args.samples,
        repetitions=args.repetitions,
        harmonics=args.harmonics,
        roi=_roi(args.roi),
        stride=args.stride,
        common_mode_correction=not args.no_common_mode_correction,
        reject_outlier_repetitions=not args.no_repetition_rejection,
        repeat_rejection_z=args.repeat_rejection_z,
        repeat_rejection_margin=args.repeat_rejection_margin,
    )
    output = save_prepared_maps(prepared, args.output)
    print(json.dumps({"output": str(output), "summary": asdict(prepared.summary)}, indent=2))


def command_prepare_multimode(args) -> None:
    from .multimode import prepare_multimode_dataset

    result = prepare_multimode_dataset(
        args.config,
        args.output,
        modes=tuple(args.modes),
        harmonics=args.harmonics,
        stride=args.stride,
        reference_condition=args.reference_condition,
        max_registration_shift=args.max_registration_shift,
        reject_outlier_repetitions=not args.no_repetition_rejection,
    )
    print(json.dumps(result, indent=2))


def command_prepare_electrical(args) -> None:
    config, project_root = load_config(args.config)
    mode_id = args.mode.upper()
    if mode_id not in config.get("modes", {}):
        raise ValueError(f"unknown mode {mode_id}")
    mode = config["modes"][mode_id]

    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else project_root / path

    sweep = resolve(mode["sweep_workbook"])
    fixed = resolve(mode["fixed_workbook"]) if mode.get("fixed_workbook") else None
    condition = load_electrical_condition(
        sweep,
        voltage_v=args.voltage,
        drive_frequency_hz=float(mode["frequency_hz"]),
        half_window_hz=float(mode["sweep_half_window_hz"]),
        fixed_workbook=fixed,
        sweep_points=args.sweep_points,
        fixed_points=args.fixed_points,
    )
    output = save_electrical_condition(condition, args.output)
    print(
        json.dumps(
            {
                "output": str(output),
                "sweep_shape": list(condition.sweep_xy.shape),
                "fixed_trace_points": int(len(condition.fixed_time_s))
                if condition.fixed_time_s is not None
                else 0,
                "summary": dict(zip(condition.summary_names, condition.summary_features.tolist())),
            },
            indent=2,
        )
    )


def command_prepare_electrical_series(args) -> None:
    config, project_root = load_config(args.config)
    mode_id = args.mode.upper()
    if mode_id not in config.get("modes", {}):
        raise ValueError(f"unknown mode {mode_id}")
    mode = config["modes"][mode_id]

    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else project_root / path

    sweep = resolve(mode["sweep_workbook"])
    fixed = resolve(mode["fixed_workbook"]) if mode.get("fixed_workbook") else None
    conditions = load_electrical_conditions(
        sweep,
        voltages_v=args.voltages,
        drive_frequency_hz=float(mode["frequency_hz"]),
        half_window_hz=float(mode["sweep_half_window_hz"]),
        fixed_workbook=fixed,
        sweep_points=args.sweep_points,
        fixed_points=args.fixed_points,
    )
    outputs = []
    for condition in conditions:
        voltage_token = f"{condition.voltage_v:g}"
        output = Path(args.output) / f"{mode_id}_{voltage_token}V_electrical.npz"
        save_electrical_condition(condition, output)
        outputs.append(str(output))
    print(json.dumps({"conditions": len(outputs), "outputs": outputs}, indent=2))


def command_prepare_reference(args) -> None:
    reference, channel_names = prepare_reference_maps(
        args.phase,
        args.intensity,
        roi=_roi(args.roi),
        stride=args.stride,
    )
    output = save_reference_maps(reference, channel_names, args.output)
    print(
        json.dumps(
            {"output": str(output), "shape": list(reference.shape), "channels": channel_names},
            indent=2,
        )
    )


def command_train_phase(args) -> None:
    from .prototype import PrototypeConfig, train_phase_prototype

    config = PrototypeConfig(
        harmonics=args.harmonics,
        stride=args.stride,
        seed=args.seed,
        autoencoder_epochs=args.autoencoder_epochs,
        diffusion_epochs=args.diffusion_epochs,
        batch_size=args.batch_size,
        sample_steps=args.sample_steps,
    )
    result = train_phase_prototype(
        args.artifacts,
        args.output,
        config=config,
        device_name=args.device,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "device": result["device"],
                "elapsed_seconds": result["elapsed_seconds"],
                "split": result["split"],
                "aggregate_metrics": result["aggregate_metrics"],
                "artifacts": result["artifacts"],
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pmut-dhm",
        description="Electrical-to-DHM acquisition audit and preprocessing pipeline",
    )
    parser.add_argument("--config", default="config/dataset.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="build an acquisition-level readiness manifest")
    audit.add_argument("--output", default="Output/idea_pipeline")
    audit.set_defaults(handler=command_audit)

    dhm = subparsers.add_parser("prepare-dhm", help="average repetitions and fit DHM harmonics")
    dhm.add_argument("--acquisition", required=True)
    dhm.add_argument("--output", required=True)
    dhm.add_argument("--samples", type=int, default=64)
    dhm.add_argument("--repetitions", type=int, default=3)
    dhm.add_argument("--harmonics", type=int, default=3)
    dhm.add_argument("--stride", type=int, default=1)
    dhm.add_argument("--roi", help="optional y0:y1,x0:x1 crop")
    dhm.add_argument("--no-common-mode-correction", action="store_true")
    dhm.add_argument("--no-repetition-rejection", action="store_true")
    dhm.add_argument("--repeat-rejection-z", type=float, default=3.5)
    dhm.add_argument("--repeat-rejection-margin", type=float, default=0.05)
    dhm.set_defaults(handler=command_prepare_dhm)

    multimode = subparsers.add_parser(
        "prepare-multimode",
        help="prepare registered phase-only artifacts and an Experiment 6 manifest",
    )
    multimode.add_argument("--output", required=True)
    multimode.add_argument("--modes", nargs="+", default=["M1", "M2", "M3", "M4", "M5"])
    multimode.add_argument("--harmonics", type=int, default=3)
    multimode.add_argument("--stride", type=int, default=8)
    multimode.add_argument("--reference-condition", default="M1_1V")
    multimode.add_argument("--max-registration-shift", type=int, default=12)
    multimode.add_argument("--no-repetition-rejection", action="store_true")
    multimode.set_defaults(handler=command_prepare_multimode)

    electrical = subparsers.add_parser(
        "prepare-electrical", help="extract one model-ready processed electrical condition"
    )
    electrical.add_argument("--mode", required=True)
    electrical.add_argument("--voltage", required=True, type=float)
    electrical.add_argument("--output", required=True)
    electrical.add_argument("--sweep-points", type=int, default=512)
    electrical.add_argument("--fixed-points", type=int, default=1024)
    electrical.set_defaults(handler=command_prepare_electrical)

    electrical_series = subparsers.add_parser(
        "prepare-electrical-series",
        help="extract several voltages while reading each workbook once",
    )
    electrical_series.add_argument("--mode", required=True)
    electrical_series.add_argument("--voltages", nargs="+", required=True, type=float)
    electrical_series.add_argument("--output", default="Output/idea_pipeline")
    electrical_series.add_argument("--sweep-points", type=int, default=512)
    electrical_series.add_argument("--fixed-points", type=int, default=1024)
    electrical_series.set_defaults(handler=command_prepare_electrical_series)

    reference = subparsers.add_parser(
        "prepare-reference", help="prepare no-actuation phase/intensity reference channels"
    )
    reference.add_argument("--phase", required=True)
    reference.add_argument("--intensity", required=True)
    reference.add_argument("--output", required=True)
    reference.add_argument("--stride", type=int, default=1)
    reference.add_argument("--roi", help="optional y0:y1,x0:x1 crop")
    reference.set_defaults(handler=command_prepare_reference)

    model = subparsers.add_parser("model-info", help="show neural-model dependency readiness")
    model.set_defaults(
        handler=lambda args: print(json.dumps({"torch_available": TORCH_AVAILABLE}, indent=2))
    )

    train = subparsers.add_parser(
        "train-phase",
        help="train the provisional acquisition-level phase-only prototype",
    )
    train.add_argument("--artifacts", default="Output/idea_pipeline")
    train.add_argument("--output", default="Output/idea_pipeline/phase_prototype_v1")
    train.add_argument("--harmonics", type=int, default=3)
    train.add_argument("--stride", type=int, default=8)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--autoencoder-epochs", type=int, default=40)
    train.add_argument("--diffusion-epochs", type=int, default=60)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--sample-steps", type=int, default=30)
    train.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    train.set_defaults(handler=command_train_phase)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
