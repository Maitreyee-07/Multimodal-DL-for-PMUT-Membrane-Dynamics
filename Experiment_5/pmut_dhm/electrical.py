"""Readers and model-ready representations for processed HF2LI data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np


SWEEP_PRIMARY_CHANNELS = ("frequency", "x", "y")
SWEEP_DERIVED_CHANNELS = ("r", "phase", "frequency_kHz", "amplitude_mV", "phase_deg")
SWEEP_UNCERTAINTY_CHANNELS = (
    "xstddev",
    "ystddev",
    "rstddev",
    "phasestddev",
    "xpwr",
    "ypwr",
    "rpwr",
    "phasepwr",
)
SWEEP_AUXILIARY_CHANNELS = (
    "auxin0",
    "auxin1",
    "auxin0stddev",
    "auxin1stddev",
    "auxin0pwr",
    "auxin1pwr",
)
SWEEP_INSTRUMENT_CHANNELS = (
    "bandwidth",
    "tc",
    "tcmeas",
    "settling",
    "grid",
    "count",
    "nexttimestamp",
    "settimestamp",
)


@dataclass(frozen=True)
class ElectricalCondition:
    detuning_hz: np.ndarray
    sweep_xy: np.ndarray
    sweep_std_xy: np.ndarray | None
    fixed_time_s: np.ndarray | None
    fixed_amplitude_v: np.ndarray | None
    summary_features: np.ndarray
    summary_names: tuple[str, ...]
    source_sweep_workbook: str
    source_fixed_workbook: str | None
    voltage_v: float
    drive_frequency_hz: float
    repetition_qc: tuple[dict[str, object], ...] = ()


def inspect_workbook(path: str | Path) -> dict[str, object]:
    """Inspect workbook sheet names and header rows without loading all data."""

    from openpyxl import load_workbook

    source = Path(path)
    workbook = load_workbook(source, read_only=True, data_only=True)
    result: dict[str, object] = {"path": str(source), "sheets": {}}
    sheets: dict[str, list[str]] = {}
    for name in workbook.sheetnames:
        row = next(workbook[name].iter_rows(min_row=1, max_row=1, values_only=True), ())
        sheets[name] = [str(value) for value in row if value is not None]
    result["sheets"] = sheets
    workbook.close()
    return result


def _apparent_q(frequency: np.ndarray, response: np.ndarray) -> tuple[float, float, float]:
    peak_index = int(np.nanargmax(response))
    peak_frequency = float(frequency[peak_index])
    peak_response = float(response[peak_index])
    threshold = peak_response / np.sqrt(2.0)
    left = np.where(response[:peak_index] <= threshold)[0]
    right = np.where(response[peak_index + 1 :] <= threshold)[0]
    if left.size == 0 or right.size == 0:
        return peak_frequency, peak_response, float("nan")
    left_frequency = frequency[left[-1]]
    right_frequency = frequency[peak_index + 1 + right[0]]
    bandwidth = right_frequency - left_frequency
    quality = peak_frequency / bandwidth if bandwidth > 0 else float("nan")
    return peak_frequency, peak_response, float(quality)


def _resample_repetitions(
    frame,
    target_frequency: np.ndarray,
    value_columns: Sequence[str],
) -> np.ndarray:
    repetitions: list[np.ndarray] = []
    for _, repeat in frame.groupby("chunk", sort=True):
        repeat = repeat.sort_values("frequency")
        frequency = repeat["frequency"].to_numpy(dtype=np.float64)
        unique_frequency, unique_index = np.unique(frequency, return_index=True)
        coverage_tolerance = max(1e-6, 1e-9 * float(np.max(np.abs(unique_frequency))))
        if (target_frequency[0] < unique_frequency[0] - coverage_tolerance or
                target_frequency[-1] > unique_frequency[-1] + coverage_tolerance):
            raise ValueError(
                f"Requested grid {target_frequency[0]:g}..{target_frequency[-1]:g} Hz exceeds "
                f"measured repetition coverage {unique_frequency[0]:g}..{unique_frequency[-1]:g} Hz; "
                "reduce sweep_half_window_hz to stay inside every repetition."
            )
        channels = []
        for column in value_columns:
            values = repeat[column].to_numpy(dtype=np.float64)[unique_index]
            channels.append(np.interp(target_frequency, unique_frequency, values))
        repetitions.append(np.stack(channels, axis=0).astype(np.float32))
    if not repetitions:
        raise ValueError("processed sweep contains no repetitions")
    return np.stack(repetitions, axis=0)


def load_processed_sweep(
    workbook_path: str | Path,
    *,
    voltage_v: float,
    drive_frequency_hz: float,
    half_window_hz: float,
    points: int = 512,
    _source_frame=None,
    reject_outlier_repetitions: bool = True,
    repeat_rejection_z: float = 3.5,
    repeat_rejection_margin: float = 0.05,
    _return_qc: bool = False,
) -> tuple:
    """Load one voltage condition as repeat x channel x detuning.

    ``x`` and ``y`` are retained as the non-redundant demodulator quadratures.
    ``r`` and ``phase`` are used for interpretable summary features, not repeated
    as neural-network channels.
    """

    import pandas as pd

    columns = [
        "chunk",
        "voltage_V",
        "frequency",
        "x",
        "y",
        "r",
        "phase",
        "xstddev",
        "ystddev",
    ]
    if _source_frame is None:
        frame = pd.read_excel(
            workbook_path,
            sheet_name="All_Sweeps_Combined",
            usecols=lambda name: name in columns,
        )
    else:
        frame = _source_frame
    frame = frame[np.isclose(frame["voltage_V"].astype(float), voltage_v)]
    interpolation_frame = frame
    lower = drive_frequency_hz - half_window_hz
    upper = drive_frequency_hz + half_window_hz
    frame = frame[(frame["frequency"] >= lower) & (frame["frequency"] <= upper)]
    if frame.empty:
        raise ValueError(
            f"no electrical samples for {voltage_v:g} V in {lower:g}..{upper:g} Hz"
        )
    target_frequency = np.linspace(lower, upper, points, dtype=np.float64)
    sweep_xy = _resample_repetitions(interpolation_frame, target_frequency, ("x", "y"))
    standard_deviation = None
    if {"xstddev", "ystddev"}.issubset(frame.columns):
        standard_deviation = _resample_repetitions(
            interpolation_frame, target_frequency, ("xstddev", "ystddev")
        )

    median_sweep = np.median(sweep_xy, axis=0)
    signal_scale = max(float(np.sqrt(np.mean(np.square(median_sweep, dtype=np.float64)))), 1e-12)
    scores = np.sqrt(
        np.mean(np.square(sweep_xy - median_sweep[None], dtype=np.float64), axis=(1, 2))
    ) / signal_scale
    score_median = float(np.median(scores))
    score_mad = float(np.median(np.abs(scores - score_median)))
    threshold = score_median + max(
        float(repeat_rejection_margin), float(repeat_rejection_z) * 1.4826 * score_mad
    )
    accepted = np.ones(len(sweep_xy), dtype=bool)
    if reject_outlier_repetitions and len(sweep_xy) >= 3:
        accepted = scores <= threshold
        minimum = min(2, len(sweep_xy))
        if int(accepted.sum()) < minimum:
            accepted[:] = False
            accepted[np.argsort(scores)[:minimum]] = True
    repetition_qc = tuple(
        {
            "repetition_index": index + 1,
            "accepted": bool(accepted[index]),
            "normalized_waveform_rmse": float(score),
            "threshold": float(threshold),
            "reason": (
                "rejection_disabled"
                if not reject_outlier_repetitions
                else "within_robust_repeat_threshold"
                if accepted[index]
                else "normalized_waveform_error_exceeds_median_plus_robust_margin"
            ),
        }
        for index, score in enumerate(scores)
    )
    sweep_xy = sweep_xy[accepted]
    if standard_deviation is not None:
        standard_deviation = standard_deviation[accepted]

    repeat_features: list[list[float]] = []
    for _, repeat in frame.groupby("chunk", sort=True):
        repeat = repeat.sort_values("frequency")
        frequency = repeat["frequency"].to_numpy(dtype=np.float64)
        response = repeat["r"].to_numpy(dtype=np.float64)
        phase = repeat["phase"].to_numpy(dtype=np.float64)
        x = repeat["x"].to_numpy(dtype=np.float64)
        y = repeat["y"].to_numpy(dtype=np.float64)
        peak_frequency, peak_response, apparent_q = _apparent_q(frequency, response)
        repeat_features.append(
            [
                float(np.interp(drive_frequency_hz, frequency, x)),
                float(np.interp(drive_frequency_hz, frequency, y)),
                float(np.interp(drive_frequency_hz, frequency, response)),
                float(np.interp(drive_frequency_hz, frequency, phase)),
                peak_frequency,
                peak_response,
                apparent_q,
            ]
        )
    all_feature_array = np.asarray(repeat_features, dtype=np.float64)
    repetition_qc = tuple(
        {
            **item,
            "apparent_q_available": bool(np.isfinite(all_feature_array[index, 6])),
        }
        for index, item in enumerate(repetition_qc)
    )
    feature_array = all_feature_array[accepted]
    summary_names = (
        "x_at_drive_mean",
        "y_at_drive_mean",
        "r_at_drive_mean",
        "phase_at_drive_rad_mean",
        "peak_frequency_hz_mean",
        "peak_r_mean",
        "apparent_q_mean",
        "r_at_drive_repeat_std",
        "peak_frequency_repeat_std_hz",
    )
    feature_means = np.asarray(
        [
            float(np.mean(column[np.isfinite(column)])) if np.isfinite(column).any() else 0.0
            for column in feature_array.T
        ],
        dtype=np.float64,
    )
    summary = np.concatenate(
        (feature_means, [np.std(feature_array[:, 2]), np.std(feature_array[:, 4])])
    ).astype(np.float32)
    detuning = target_frequency - drive_frequency_hz
    result = (detuning, sweep_xy, standard_deviation, summary, summary_names)
    return (*result, repetition_qc) if _return_qc else result


def load_fixed_resonance_trace(
    workbook_path: str | Path,
    *,
    voltage_v: float,
    points: int = 1024,
    _source_frame=None,
) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    if _source_frame is None:
        frame = pd.read_excel(
            workbook_path,
            sheet_name="All_Data_Combined",
            usecols=["voltage_V", "Time_s", "Amplitude_V"],
        )
    else:
        frame = _source_frame
    frame = frame[np.isclose(frame["voltage_V"].astype(float), voltage_v)].sort_values("Time_s")
    if frame.empty:
        raise ValueError(f"no fixed-resonance trace for {voltage_v:g} V")
    time = frame["Time_s"].to_numpy(dtype=np.float64)
    amplitude = frame["Amplitude_V"].to_numpy(dtype=np.float64)
    unique_time, unique_index = np.unique(time, return_index=True)
    target_time = np.linspace(unique_time[0], unique_time[-1], points, dtype=np.float64)
    target_amplitude = np.interp(target_time, unique_time, amplitude[unique_index])
    return target_time, target_amplitude.astype(np.float32)


def load_electrical_condition(
    sweep_workbook: str | Path,
    *,
    voltage_v: float,
    drive_frequency_hz: float,
    half_window_hz: float,
    fixed_workbook: str | Path | None = None,
    sweep_points: int = 512,
    fixed_points: int = 1024,
    _sweep_frame=None,
    _fixed_frame=None,
    reject_outlier_repetitions: bool = True,
    repeat_rejection_z: float = 3.5,
    repeat_rejection_margin: float = 0.05,
) -> ElectricalCondition:
    detuning, sweep, sweep_std, summary, names, repetition_qc = load_processed_sweep(
        sweep_workbook,
        voltage_v=voltage_v,
        drive_frequency_hz=drive_frequency_hz,
        half_window_hz=half_window_hz,
        points=sweep_points,
        _source_frame=_sweep_frame,
        reject_outlier_repetitions=reject_outlier_repetitions,
        repeat_rejection_z=repeat_rejection_z,
        repeat_rejection_margin=repeat_rejection_margin,
        _return_qc=True,
    )
    fixed_time = None
    fixed_amplitude = None
    if fixed_workbook is not None:
        fixed_time, fixed_amplitude = load_fixed_resonance_trace(
            fixed_workbook,
            voltage_v=voltage_v,
            points=fixed_points,
            _source_frame=_fixed_frame,
        )
    return ElectricalCondition(
        detuning_hz=detuning.astype(np.float32),
        sweep_xy=sweep,
        sweep_std_xy=sweep_std,
        fixed_time_s=fixed_time,
        fixed_amplitude_v=fixed_amplitude,
        summary_features=summary,
        summary_names=names,
        source_sweep_workbook=str(sweep_workbook),
        source_fixed_workbook=str(fixed_workbook) if fixed_workbook is not None else None,
        voltage_v=float(voltage_v),
        drive_frequency_hz=float(drive_frequency_hz),
        repetition_qc=repetition_qc,
    )


def load_electrical_conditions(
    sweep_workbook: str | Path,
    *,
    voltages_v: Sequence[float],
    drive_frequency_hz: float,
    half_window_hz: float,
    fixed_workbook: str | Path | None = None,
    sweep_points: int = 512,
    fixed_points: int = 1024,
    reject_outlier_repetitions: bool = True,
    repeat_rejection_z: float = 3.5,
    repeat_rejection_margin: float = 0.05,
) -> list[ElectricalCondition]:
    """Load several voltages while parsing each source workbook only once."""

    import pandas as pd

    sweep_columns = [
        "chunk",
        "voltage_V",
        "frequency",
        "x",
        "y",
        "r",
        "phase",
        "xstddev",
        "ystddev",
    ]
    sweep_frame = pd.read_excel(
        sweep_workbook,
        sheet_name="All_Sweeps_Combined",
        usecols=lambda name: name in sweep_columns,
    )
    fixed_frame = None
    if fixed_workbook is not None:
        fixed_frame = pd.read_excel(
            fixed_workbook,
            sheet_name="All_Data_Combined",
            usecols=["voltage_V", "Time_s", "Amplitude_V"],
        )
    return [
        load_electrical_condition(
            sweep_workbook,
            voltage_v=float(voltage),
            drive_frequency_hz=drive_frequency_hz,
            half_window_hz=half_window_hz,
            fixed_workbook=fixed_workbook,
            sweep_points=sweep_points,
            fixed_points=fixed_points,
            _sweep_frame=sweep_frame,
            _fixed_frame=fixed_frame,
            reject_outlier_repetitions=reject_outlier_repetitions,
            repeat_rejection_z=repeat_rejection_z,
            repeat_rejection_margin=repeat_rejection_margin,
        )
        for voltage in voltages_v
    ]


def save_electrical_condition(condition: ElectricalCondition, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "detuning_hz": condition.detuning_hz,
        "sweep_xy": condition.sweep_xy,
        "summary_features": condition.summary_features,
        "summary_names": np.asarray(condition.summary_names),
        "voltage_v": np.asarray(condition.voltage_v),
        "drive_frequency_hz": np.asarray(condition.drive_frequency_hz),
        "repeat_qc_json": np.asarray(json.dumps(condition.repetition_qc)),
    }
    if condition.sweep_std_xy is not None:
        payload["sweep_std_xy"] = condition.sweep_std_xy
    if condition.fixed_time_s is not None:
        payload["fixed_time_s"] = condition.fixed_time_s
    if condition.fixed_amplitude_v is not None:
        payload["fixed_amplitude_v"] = condition.fixed_amplitude_v
    np.savez_compressed(destination, **payload)
    return destination
