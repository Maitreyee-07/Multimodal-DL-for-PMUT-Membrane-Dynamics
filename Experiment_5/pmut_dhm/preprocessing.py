"""Acquisition-level DHM preprocessing.

The routines keep vibration cycles intact, aggregate stored repetitions, remove
frame-wise common optical phase drift using a static border region, and fit a
compact harmonic representation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .dhm_io import list_maps, read_dhm_bin, validate_consistent_headers
from .harmonics import (
    HarmonicFit,
    circular_coherence,
    circular_mean,
    circular_rmse,
    fit_harmonics,
    infer_sequence_layout,
    uniform_phase_positions,
)
from .normalization import intensity_log1p, phase_to_unit_channels


@dataclass(frozen=True)
class PreparationSummary:
    source_directory: str
    map_kind: str
    source_frame_count: int
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    samples_per_period: int
    repetitions_requested: int
    repetitions_stored: int
    accepted_repetitions: list[int]
    rejected_repetitions: list[int]
    repetition_qc: list[dict[str, object]]
    duplicate_endpoint: bool
    phase_positions_source: str
    harmonics: int
    harmonic_residual_rmse: float
    repeat_coherence_mean: float | None
    endpoint_rmse: float | None
    common_mode_correction: bool
    common_mode_offsets_rad: list[float]


@dataclass(frozen=True)
class PreparedMaps:
    cycle: np.ndarray
    fit: HarmonicFit
    phase_positions_rad: np.ndarray
    repeat_coherence: np.ndarray | None
    summary: PreparationSummary


def _border_mask(shape: tuple[int, int], fraction: float = 0.08) -> np.ndarray:
    height, width = shape
    thickness = max(1, int(round(min(height, width) * fraction)))
    mask = np.zeros(shape, dtype=bool)
    mask[:thickness, :] = True
    mask[-thickness:, :] = True
    mask[:, :thickness] = True
    mask[:, -thickness:] = True
    return mask


def _circular_offset(frame: np.ndarray, anchor: np.ndarray, mask: np.ndarray) -> float:
    difference = frame[mask] - anchor[mask]
    return float(np.angle(np.mean(np.exp(1j * difference))))


def _discover_kind_directory(directory: str | Path, kind: str) -> Path:
    source = Path(directory)
    if list_maps(source, kind):
        return source
    candidates = [path.parent for path in source.rglob(f"*_{kind}.bin")]
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0]
    if not unique:
        raise FileNotFoundError(f"no *_{kind}.bin files found below {source}")
    raise ValueError(f"multiple {kind} map directories found below {source}: {unique}")


def _load_repetition_averaged_cycle(
    paths: Sequence[Path],
    *,
    samples_per_period: int,
    repetitions: int,
    roi: tuple[slice, slice] | None,
    stride: int,
    circular: bool,
    common_mode_correction: bool,
    reject_outlier_repetitions: bool,
    repeat_rejection_z: float,
    repeat_rejection_margin: float,
) -> tuple[np.ndarray, np.ndarray | None, list[float], float | None, object, list[dict[str, object]]]:
    layout = infer_sequence_layout(len(paths), samples_per_period, repetitions)
    header = validate_consistent_headers(paths)
    anchor, _ = read_dhm_bin(paths[0], roi=roi, stride=stride)
    border = _border_mask(anchor.shape)
    repetition_cycles = np.empty(
        (layout.stored_repetitions, samples_per_period, *anchor.shape), dtype=np.float32
    )
    offsets = [0.0] * layout.used_frames

    for repetition in range(layout.stored_repetitions):
        for phase_index in range(samples_per_period):
            frame_index = repetition * samples_per_period + phase_index
            frame, _ = read_dhm_bin(paths[frame_index], roi=roi, stride=stride)
            if circular and common_mode_correction:
                offset = _circular_offset(frame, anchor, border)
                offsets[frame_index] = offset
                frame = np.angle(np.exp(1j * (frame - offset))).astype(np.float32)
            repetition_cycles[repetition, phase_index] = frame

    if circular:
        consensus = circular_mean(repetition_cycles, axis=0)
        differences = np.angle(np.exp(1j * (repetition_cycles - consensus[None])))
    else:
        consensus = np.mean(repetition_cycles, axis=0, dtype=np.float64)
        scale = max(float(np.sqrt(np.mean(np.square(consensus, dtype=np.float64)))), 1e-8)
        differences = (repetition_cycles - consensus[None]) / scale
    scores = np.sqrt(np.mean(np.square(differences, dtype=np.float64), axis=tuple(range(1, differences.ndim))))
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    threshold = median + max(float(repeat_rejection_margin), float(repeat_rejection_z) * 1.4826 * mad)
    accepted = np.ones(layout.stored_repetitions, dtype=bool)
    if reject_outlier_repetitions and layout.stored_repetitions >= 3:
        accepted = scores <= threshold
        minimum = min(2, layout.stored_repetitions)
        if int(accepted.sum()) < minimum:
            accepted[:] = False
            accepted[np.argsort(scores)[:minimum]] = True
    repetition_qc = []
    for index, score in enumerate(scores):
        is_accepted = bool(accepted[index])
        if is_accepted:
            reason = "within_robust_repeat_threshold"
        elif reject_outlier_repetitions:
            reason = "repeat_error_exceeds_median_plus_robust_margin"
        else:
            reason = "rejection_disabled"
        repetition_qc.append(
            {
                "repetition_index": index + 1,
                "accepted": is_accepted,
                "error_score": float(score),
                "threshold": float(threshold),
                "reason": reason,
            }
        )
    retained = repetition_cycles[accepted]
    if circular:
        cycle = circular_mean(retained, axis=0)
        coherence = np.mean(circular_coherence(retained, axis=0), axis=0).astype(np.float32)
    else:
        cycle = np.mean(retained, axis=0, dtype=np.float64).astype(np.float32)
        coherence = None

    endpoint_rmse = None
    if layout.has_duplicate_endpoint:
        endpoint, _ = read_dhm_bin(paths[layout.used_frames], roi=roi, stride=stride)
        if circular:
            if common_mode_correction:
                endpoint_offset = _circular_offset(endpoint, anchor, border)
                endpoint = np.angle(np.exp(1j * (endpoint - endpoint_offset))).astype(np.float32)
            endpoint_rmse = circular_rmse(endpoint, cycle[0])
        else:
            endpoint_rmse = float(np.sqrt(np.mean(np.square(endpoint - cycle[0]))))
    return cycle, coherence, offsets, endpoint_rmse, (layout, header), repetition_qc


def prepare_phase_acquisition(
    directory: str | Path,
    *,
    samples_per_period: int = 64,
    repetitions: int = 3,
    harmonics: int = 3,
    phase_positions_rad: Sequence[float] | None = None,
    roi: tuple[slice, slice] | None = None,
    stride: int = 1,
    common_mode_correction: bool = True,
    reject_outlier_repetitions: bool = True,
    repeat_rejection_z: float = 3.5,
    repeat_rejection_margin: float = 0.05,
) -> PreparedMaps:
    """Prepare wrapped optical phase maps for model training."""

    map_directory = _discover_kind_directory(directory, "phase")
    paths = list_maps(map_directory, "phase")
    cycle, coherence, offsets, endpoint_rmse, details, repetition_qc = _load_repetition_averaged_cycle(
        paths,
        samples_per_period=samples_per_period,
        repetitions=repetitions,
        roi=roi,
        stride=stride,
        circular=True,
        common_mode_correction=common_mode_correction,
        reject_outlier_repetitions=reject_outlier_repetitions,
        repeat_rejection_z=repeat_rejection_z,
        repeat_rejection_margin=repeat_rejection_margin,
    )
    layout, header = details
    if phase_positions_rad is None:
        positions = uniform_phase_positions(samples_per_period)
        position_source = "uniform_assumption_missing_strobo_metadata"
    else:
        positions = np.asarray(phase_positions_rad, dtype=np.float64)
        if positions.shape != (samples_per_period,):
            raise ValueError("phase_positions_rad has the wrong length")
        position_source = "recorded_metadata"
    fit = fit_harmonics(cycle, positions, harmonics, unwrap_phase=True)
    summary = PreparationSummary(
        source_directory=str(map_directory),
        map_kind="phase",
        source_frame_count=len(paths),
        source_width=header.width,
        source_height=header.height,
        output_width=cycle.shape[2],
        output_height=cycle.shape[1],
        samples_per_period=samples_per_period,
        repetitions_requested=repetitions,
        repetitions_stored=layout.stored_repetitions,
        accepted_repetitions=[q["repetition_index"] for q in repetition_qc if q["accepted"]],
        rejected_repetitions=[q["repetition_index"] for q in repetition_qc if not q["accepted"]],
        repetition_qc=repetition_qc,
        duplicate_endpoint=layout.has_duplicate_endpoint,
        phase_positions_source=position_source,
        harmonics=harmonics,
        harmonic_residual_rmse=fit.residual_rmse,
        repeat_coherence_mean=float(np.mean(coherence)) if coherence is not None else None,
        endpoint_rmse=endpoint_rmse,
        common_mode_correction=common_mode_correction,
        common_mode_offsets_rad=offsets,
    )
    return PreparedMaps(cycle, fit, positions, coherence, summary)


def prepare_intensity_acquisition(
    directory: str | Path,
    *,
    samples_per_period: int = 64,
    repetitions: int = 3,
    harmonics: int = 3,
    phase_positions_rad: Sequence[float] | None = None,
    roi: tuple[slice, slice] | None = None,
    stride: int = 1,
) -> PreparedMaps:
    """Prepare intensity maps using log1p before harmonic fitting."""

    map_directory = _discover_kind_directory(directory, "intensity")
    paths = list_maps(map_directory, "intensity")
    cycle, _, offsets, endpoint_rmse, details, repetition_qc = _load_repetition_averaged_cycle(
        paths,
        samples_per_period=samples_per_period,
        repetitions=repetitions,
        roi=roi,
        stride=stride,
        circular=False,
        common_mode_correction=False,
        reject_outlier_repetitions=False,
        repeat_rejection_z=3.5,
        repeat_rejection_margin=0.05,
    )
    layout, header = details
    log_cycle = intensity_log1p(cycle)
    if phase_positions_rad is None:
        positions = uniform_phase_positions(samples_per_period)
        position_source = "uniform_assumption_missing_strobo_metadata"
    else:
        positions = np.asarray(phase_positions_rad, dtype=np.float64)
        if positions.shape != (samples_per_period,):
            raise ValueError("phase_positions_rad has the wrong length")
        position_source = "recorded_metadata"
    fit = fit_harmonics(log_cycle, positions, harmonics, unwrap_phase=False)
    summary = PreparationSummary(
        source_directory=str(map_directory),
        map_kind="intensity_log1p",
        source_frame_count=len(paths),
        source_width=header.width,
        source_height=header.height,
        output_width=cycle.shape[2],
        output_height=cycle.shape[1],
        samples_per_period=samples_per_period,
        repetitions_requested=repetitions,
        repetitions_stored=layout.stored_repetitions,
        accepted_repetitions=[q["repetition_index"] for q in repetition_qc if q["accepted"]],
        rejected_repetitions=[q["repetition_index"] for q in repetition_qc if not q["accepted"]],
        repetition_qc=repetition_qc,
        duplicate_endpoint=layout.has_duplicate_endpoint,
        phase_positions_source=position_source,
        harmonics=harmonics,
        harmonic_residual_rmse=fit.residual_rmse,
        repeat_coherence_mean=None,
        endpoint_rmse=endpoint_rmse,
        common_mode_correction=False,
        common_mode_offsets_rad=offsets,
    )
    return PreparedMaps(log_cycle, fit, positions, None, summary)


def save_prepared_maps(
    prepared: PreparedMaps,
    output_path: str | Path,
    *,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Save model-ready harmonic maps and acquisition-level QC metadata."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "cycle": prepared.cycle.astype(np.float32),
        "dc": prepared.fit.dc.astype(np.float32),
        "coefficients": prepared.fit.coefficients.astype(np.float32),
        "phase_positions_rad": prepared.phase_positions_rad.astype(np.float64),
        "summary_json": np.asarray(json.dumps(asdict(prepared.summary))),
    }
    if prepared.repeat_coherence is not None:
        payload["repeat_coherence"] = prepared.repeat_coherence.astype(np.float32)
    if metadata:
        for key, value in metadata.items():
            if key in payload:
                raise ValueError(f"Prepared-map metadata conflicts with array {key}")
            payload[key] = np.asarray(value)
    np.savez_compressed(destination, **payload)
    return destination


def prepare_reference_maps(
    phase_path: str | Path,
    intensity_path: str | Path,
    *,
    roi: tuple[slice, slice] | None = None,
    stride: int = 1,
) -> tuple[np.ndarray, tuple[str, str, str]]:
    """Create [cos(reference phase), sin(reference phase), log1p(intensity)]."""

    phase, phase_header = read_dhm_bin(phase_path, roi=roi, stride=stride)
    intensity, intensity_header = read_dhm_bin(intensity_path, roi=roi, stride=stride)
    if (phase_header.width, phase_header.height) != (
        intensity_header.width,
        intensity_header.height,
    ):
        raise ValueError("reference phase and intensity dimensions do not match")
    if phase.shape != intensity.shape:
        raise ValueError("reference phase and intensity crops do not match")
    phase_channels = phase_to_unit_channels(phase)
    reference = np.concatenate((phase_channels, intensity_log1p(intensity)[None]), axis=0)
    return reference.astype(np.float32), ("phase_cos", "phase_sin", "intensity_log1p")


def save_reference_maps(
    reference: np.ndarray,
    channel_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        reference=np.asarray(reference, dtype=np.float32),
        channel_names=np.asarray(tuple(channel_names)),
    )
    return destination
