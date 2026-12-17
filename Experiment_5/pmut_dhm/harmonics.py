"""Periodic sequence handling and harmonic target extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SequenceLayout:
    samples_per_period: int
    requested_repetitions: int
    stored_repetitions: int
    has_duplicate_endpoint: bool
    preaveraged: bool

    @property
    def used_frames(self) -> int:
        return self.samples_per_period * self.stored_repetitions


@dataclass(frozen=True)
class HarmonicFit:
    dc: np.ndarray
    coefficients: np.ndarray
    residual_rmse: float
    harmonics: int

    @property
    def channel_names(self) -> list[str]:
        names: list[str] = []
        for harmonic in range(1, self.harmonics + 1):
            names.extend((f"C{harmonic}", f"S{harmonic}"))
        return names


def infer_sequence_layout(
    frame_count: int,
    samples_per_period: int,
    repetitions: int,
) -> SequenceLayout:
    """Infer whether repetitions and a duplicated endpoint are stored."""

    if frame_count <= 0 or samples_per_period <= 0 or repetitions <= 0:
        raise ValueError("frame count, samples and repetitions must be positive")
    repeated = samples_per_period * repetitions
    if frame_count == repeated or frame_count == repeated + 1:
        return SequenceLayout(
            samples_per_period=samples_per_period,
            requested_repetitions=repetitions,
            stored_repetitions=repetitions,
            has_duplicate_endpoint=frame_count == repeated + 1,
            preaveraged=False,
        )
    if frame_count == samples_per_period or frame_count == samples_per_period + 1:
        return SequenceLayout(
            samples_per_period=samples_per_period,
            requested_repetitions=repetitions,
            stored_repetitions=1,
            has_duplicate_endpoint=frame_count == samples_per_period + 1,
            preaveraged=repetitions > 1,
        )
    raise ValueError(
        f"cannot map {frame_count} frames to {samples_per_period} samples/period "
        f"and {repetitions} repetitions"
    )


def uniform_phase_positions(samples_per_period: int) -> np.ndarray:
    return np.linspace(0.0, 2.0 * np.pi, samples_per_period, endpoint=False, dtype=np.float64)


def circular_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Circular mean in radians, returned in [-pi, pi]."""

    values = np.asarray(values)
    return np.angle(np.mean(np.exp(1j * values), axis=axis)).astype(np.float32)


def circular_coherence(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values)
    return np.abs(np.mean(np.exp(1j * values), axis=axis)).astype(np.float32)


def circular_difference(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * (np.asarray(prediction) - np.asarray(target))))


def circular_rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    difference = circular_difference(prediction, target)
    return float(np.sqrt(np.mean(np.square(difference, dtype=np.float64))))


def design_matrix(phase_positions: Sequence[float], harmonics: int) -> np.ndarray:
    theta = np.asarray(phase_positions, dtype=np.float64)
    if theta.ndim != 1:
        raise ValueError("phase_positions must be one-dimensional")
    columns = [np.ones_like(theta)]
    for harmonic in range(1, harmonics + 1):
        columns.extend((np.cos(harmonic * theta), np.sin(harmonic * theta)))
    return np.column_stack(columns)


def fit_harmonics(
    sequence: np.ndarray,
    phase_positions: Sequence[float],
    harmonics: int = 1,
    *,
    unwrap_phase: bool = False,
    pixel_chunk: int = 262_144,
) -> HarmonicFit:
    """Least-squares fit of DC and C/S maps for arbitrary phase positions.

    The first axis of ``sequence`` is temporal.  Wrapped optical phase should
    use ``unwrap_phase=True`` after common-mode correction and repetition
    aggregation.
    """

    values = np.asarray(sequence)
    if values.ndim < 2:
        raise ValueError("sequence must have shape [time, ...]")
    theta = np.asarray(phase_positions, dtype=np.float64)
    if len(theta) != values.shape[0]:
        raise ValueError("number of phase positions must match sequence length")
    if harmonics < 1:
        raise ValueError("harmonics must be positive")
    if len(theta) < 2 * harmonics + 1:
        raise ValueError("not enough samples for requested harmonic order")

    work = values.astype(np.float64, copy=False)
    if unwrap_phase:
        work = np.unwrap(work, axis=0)
    matrix = design_matrix(theta, harmonics)
    projection = np.linalg.pinv(matrix)
    flat = work.reshape(work.shape[0], -1)
    fitted = np.empty((matrix.shape[1], flat.shape[1]), dtype=np.float32)
    squared_error = 0.0
    value_count = 0
    for start in range(0, flat.shape[1], pixel_chunk):
        stop = min(start + pixel_chunk, flat.shape[1])
        block = flat[:, start:stop]
        parameters = projection @ block
        fitted[:, start:stop] = parameters.astype(np.float32)
        residual = block - matrix @ parameters
        squared_error += float(np.sum(np.square(residual, dtype=np.float64)))
        value_count += residual.size
    spatial_shape = values.shape[1:]
    dc = fitted[0].reshape(spatial_shape)
    coefficients = fitted[1:].reshape((2 * harmonics, *spatial_shape))
    return HarmonicFit(
        dc=dc,
        coefficients=coefficients,
        residual_rmse=float(np.sqrt(squared_error / value_count)),
        harmonics=harmonics,
    )


def render_harmonics(
    fit: HarmonicFit,
    phase_positions: Sequence[float],
    *,
    include_dc: bool = True,
) -> np.ndarray:
    theta = np.asarray(phase_positions, dtype=np.float64)
    result = np.zeros((len(theta), *fit.dc.shape), dtype=np.float32)
    if include_dc:
        result += fit.dc[None, ...]
    for harmonic in range(1, fit.harmonics + 1):
        cosine = fit.coefficients[2 * (harmonic - 1)]
        sine = fit.coefficients[2 * (harmonic - 1) + 1]
        shape = (len(theta),) + (1,) * fit.dc.ndim
        result += np.cos(harmonic * theta).reshape(shape).astype(np.float32) * cosine
        result += np.sin(harmonic * theta).reshape(shape).astype(np.float32) * sine
    return result
