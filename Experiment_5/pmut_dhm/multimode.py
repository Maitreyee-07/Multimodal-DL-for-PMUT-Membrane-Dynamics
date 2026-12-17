"""End-to-end phase-only preparation for the Experiment 6 benchmark."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .electrical import load_electrical_conditions, save_electrical_condition
from .manifest import build_manifest, load_config
from .preprocessing import prepare_phase_acquisition, save_prepared_maps
from .registration import register_prepared_maps


def _resolve(root: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare_multimode_dataset(
    config_path: str | Path,
    output_directory: str | Path,
    *,
    modes: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5"),
    harmonics: int = 3,
    stride: int = 8,
    reference_condition: str = "M1_1V",
    max_registration_shift: int = 12,
    reject_outlier_repetitions: bool = True,
) -> dict[str, object]:
    """Prepare registered DHM targets, filtered electrical repeats and a strict manifest."""

    config, project_root = load_config(config_path)
    modes = tuple(value.upper() for value in modes)
    unknown = set(modes) - set(config.get("modes", {}))
    if unknown:
        raise ValueError(f"Unknown configured modes: {sorted(unknown)}")
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    audit = [record for record in build_manifest(config_path) if record.mode_id in modes]
    by_id = {record.condition_id: record for record in audit}
    expected_ids = {f"{mode}_{voltage}V" for mode in modes for voltage in range(1, 11)}
    if set(by_id) != expected_ids:
        missing = sorted(expected_ids - set(by_id))
        extra = sorted(set(by_id) - expected_ids)
        raise ValueError(f"Expected ten voltage acquisitions per mode; missing={missing}, extra={extra}")
    blocked = [record.condition_id for record in audit if not record.usable_for_phase_baseline]
    if blocked:
        raise ValueError(f"Phase/electrical readiness audit blocked: {blocked}")
    if reference_condition not in by_id:
        raise ValueError(f"Registration reference is not selected: {reference_condition}")

    electrical_conditions = {}
    for mode in modes:
        mode_config = config["modes"][mode]
        conditions = load_electrical_conditions(
            _resolve(project_root, mode_config["sweep_workbook"]),
            voltages_v=range(1, 11),
            drive_frequency_hz=float(mode_config["frequency_hz"]),
            half_window_hz=float(mode_config["sweep_half_window_hz"]),
            fixed_workbook=_resolve(project_root, mode_config.get("fixed_workbook")),
            reject_outlier_repetitions=reject_outlier_repetitions,
        )
        electrical_conditions.update(
            {f"{mode}_{condition.voltage_v:g}V": condition for condition in conditions}
        )

    ordered_ids = [reference_condition] + sorted(
        expected_ids - {reference_condition},
        key=lambda value: (int(value.split("_")[0][1:]), float(value.split("_")[1][:-1])),
    )
    reference_dc = None
    entries = []
    quality_control = []
    preprocessing_version = f"phase-h{harmonics}-stride{stride}-registered-translation-v1"
    voltage_convention = str(config.get("voltage_convention", "unspecified"))

    for condition_id in ordered_ids:
        record = by_id[condition_id]
        electrical = electrical_conditions[condition_id]
        prepared = prepare_phase_acquisition(
            record.acquisition_directory,
            samples_per_period=int(config["samples_per_period"]),
            repetitions=int(config["repetitions"]),
            harmonics=harmonics,
            stride=stride,
            reject_outlier_repetitions=reject_outlier_repetitions,
        )
        if reference_dc is None:
            reference_dc = np.array(prepared.fit.dc, copy=True)
            registration = {
                "method": "declared_reference_identity",
                "shift_y_pixels": 0,
                "shift_x_pixels": 0,
                "similarity_after_registration": 1.0,
                "border_fill": "none",
                "lateral_pixel_scale": None,
                "coordinate_units": "downsampled_pixels",
            }
        else:
            prepared, registration = register_prepared_maps(
                prepared, reference_dc, max_shift_pixels=max_registration_shift
            )

        phase_name = f"{condition_id}_phase_h{harmonics}_stride{stride}.npz"
        electrical_name = f"{condition_id}_electrical.npz"
        save_prepared_maps(
            prepared,
            output / phase_name,
            metadata={
                "voltage_v": record.voltage_v,
                "drive_frequency_hz": record.canonical_frequency_hz,
                "mode": record.mode_id,
                "registration_json": json.dumps(registration),
                "coordinate_system_json": json.dumps(
                    {
                        "reference_condition": reference_condition,
                        "shape": list(prepared.fit.dc.shape),
                        "units": "downsampled_pixels",
                        "raw_pixels_per_output_pixel": stride,
                        "lateral_pixel_scale": None,
                    }
                ),
            },
        )
        save_electrical_condition(electrical, output / electrical_name)
        mode_config = config["modes"][record.mode_id]
        entries.append(
            {
                "condition_id": condition_id,
                "group_id": condition_id,
                "mode": record.mode_id,
                "device_id": str(config.get("device_id", "pmut_device_1")),
                "session_id": str(config.get("session_id", "dataset_1")),
                "repetition_id": "accepted_repeat_aggregate",
                "voltage_v": record.voltage_v,
                "voltage_convention": voltage_convention,
                "drive_frequency_hz": record.canonical_frequency_hz,
                "preprocessing_version": preprocessing_version,
                "electrical_path": electrical_name,
                "phase_path": phase_name,
                "registration": registration,
                "frequency_provenance": mode_config.get(
                    "frequency_verification_note",
                    mode_config.get("note", "configured resonant frequency; verify against acquisition metadata"),
                ),
            }
        )
        quality_control.append(
            {
                "condition_id": condition_id,
                "registration": registration,
                "dhm": asdict(prepared.summary),
                "electrical_repetitions": list(electrical.repetition_qc),
            }
        )
        print(f"Prepared {condition_id}", flush=True)

    entries.sort(key=lambda item: (int(item["mode"][1:]), float(item["voltage_v"])))
    manifest = {
        "schema_version": 1,
        "task": "electrical_to_dynamic_dhm_phase_only",
        "coordinate_system": {
            "reference_condition": reference_condition,
            "registration": "integer translation on wrap-safe DC-phase gradients",
            "units": "downsampled_pixels",
            "raw_pixels_per_output_pixel": stride,
            "lateral_pixel_scale": None,
            "mask": None,
        },
        "intensity_targets": False,
        "acquisitions": entries,
    }
    manifest_path = output / "experiment6_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    qc_path = output / "quality_control.json"
    qc_path.write_text(json.dumps(quality_control, indent=2), encoding="utf-8")
    result = {
        "conditions": len(entries),
        "modes": list(modes),
        "manifest": str(manifest_path.resolve()),
        "quality_control": str(qc_path.resolve()),
        "preprocessing_version": preprocessing_version,
        "phase_only": True,
        "mask": None,
        "lateral_pixel_scale": None,
    }
    (output / "dataset_build_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
