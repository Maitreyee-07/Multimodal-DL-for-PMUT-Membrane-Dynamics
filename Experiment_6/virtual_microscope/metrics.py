"""NumPy evaluation metrics for predicted harmonic phase maps."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .data import Acquisition


def render_harmonics(coefficients: np.ndarray, phase_positions: np.ndarray) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64)
    phase_positions = np.asarray(phase_positions, dtype=np.float64)
    harmonics = coefficients.shape[0] // 2
    rendered = np.zeros((len(phase_positions), *coefficients.shape[-2:]), dtype=np.float64)
    for harmonic in range(1, harmonics + 1):
        rendered += coefficients[2 * (harmonic - 1)][None] * np.cos(
            harmonic * phase_positions
        )[:, None, None]
        rendered += coefficients[2 * (harmonic - 1) + 1][None] * np.sin(
            harmonic * phase_positions
        )[:, None, None]
    return rendered.astype(np.float32)


def circular_difference(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * (np.asarray(prediction) - np.asarray(target))))


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    difference = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(difference))))


def r2_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    residual = np.sum(np.square(prediction - target))
    denominator = np.sum(np.square(target - target.mean()))
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(1.0 - residual / denominator)


def circular_rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    difference = circular_difference(prediction, target)
    return float(np.sqrt(np.mean(np.square(difference, dtype=np.float64))))


def circular_r2_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """R2 using circular residuals and the variance of wrapped target phase."""

    target_wrapped = np.angle(np.exp(1j * np.asarray(target, dtype=np.float64)))
    residual = circular_difference(prediction, target_wrapped)
    denominator = np.sum(np.square(target_wrapped - target_wrapped.mean()))
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(1.0 - np.sum(np.square(residual)) / denominator)


def measured_dynamic_cycle(record: Acquisition) -> np.ndarray:
    return np.angle(
        np.exp(1j * (record.measured_cycle.astype(np.float64) - record.dc[None].astype(np.float64)))
    ).astype(np.float32)


def condition_metrics(
    prediction: np.ndarray, record: Acquisition
) -> tuple[dict[str, float], dict[str, np.ndarray | int]]:
    predicted_cycle = render_harmonics(prediction, record.phase_positions)
    target_harmonic_cycle = render_harmonics(record.coefficients, record.phase_positions)
    measured_cycle = measured_dynamic_cycle(record)
    mask = record.mask
    selected_index = int(np.argmax(np.sqrt(np.mean(np.square(measured_cycle[:, mask]), axis=1))))
    selected_prediction = predicted_cycle[selected_index]
    selected_target = measured_cycle[selected_index]
    values = {
        "coefficient_rmse_rad": rmse(prediction[:, mask], record.coefficients[:, mask]),
        "coefficient_r2": r2_score(prediction[:, mask], record.coefficients[:, mask]),
        "harmonic_cycle_rmse_rad": rmse(predicted_cycle[:, mask], target_harmonic_cycle[:, mask]),
        "harmonic_cycle_r2": r2_score(predicted_cycle[:, mask], target_harmonic_cycle[:, mask]),
        "measured_dynamic_circular_rmse_rad": circular_rmse(predicted_cycle[:, mask], measured_cycle[:, mask]),
        "measured_dynamic_circular_r2": circular_r2_score(predicted_cycle[:, mask], measured_cycle[:, mask]),
        "selected_map_circular_rmse_rad": circular_rmse(
            selected_prediction[mask], selected_target[mask]
        ),
        "selected_map_circular_r2": circular_r2_score(selected_prediction[mask], selected_target[mask]),
        "harmonic_representation_circular_rmse_rad": circular_rmse(
            target_harmonic_cycle[:, mask], measured_cycle[:, mask]
        ),
        "selected_phase_index": float(selected_index),
        "selected_phase_angle_rad": float(record.phase_positions[selected_index]),
        "retained_pixels": int(mask.sum()),
        "total_pixels": int(mask.size),
    }
    arrays: dict[str, np.ndarray | int] = {
        "predicted_cycle": predicted_cycle,
        "target_harmonic_cycle": target_harmonic_cycle,
        "measured_dynamic_cycle": measured_cycle,
        "selected_index": selected_index,
    }
    return values, arrays


def aggregate_prediction_metrics(
    pairs: Iterable[tuple[np.ndarray, Acquisition]],
) -> dict[str, float]:
    predictions = []
    coefficient_targets = []
    predicted_cycles = []
    harmonic_cycles = []
    measured_cycles = []
    representation_cycles = []
    for prediction, record in pairs:
        mask = record.mask
        predictions.append(np.asarray(prediction)[:, mask].ravel())
        coefficient_targets.append(record.coefficients[:, mask].ravel())
        predicted_cycle = render_harmonics(prediction, record.phase_positions)
        target_cycle = render_harmonics(record.coefficients, record.phase_positions)
        measured_cycle = measured_dynamic_cycle(record)
        predicted_cycles.append(predicted_cycle[:, mask].ravel())
        harmonic_cycles.append(target_cycle[:, mask].ravel())
        measured_cycles.append(measured_cycle[:, mask].ravel())
        representation_cycles.append(target_cycle[:, mask].ravel())
    prediction_array = np.concatenate(predictions)
    coefficient_array = np.concatenate(coefficient_targets)
    predicted_cycle_array = np.concatenate(predicted_cycles)
    harmonic_cycle_array = np.concatenate(harmonic_cycles)
    measured_cycle_array = np.concatenate(measured_cycles)
    representation_array = np.concatenate(representation_cycles)
    return {
        "coefficient_rmse_rad": rmse(prediction_array, coefficient_array),
        "coefficient_r2": r2_score(prediction_array, coefficient_array),
        "harmonic_cycle_rmse_rad": rmse(predicted_cycle_array, harmonic_cycle_array),
        "harmonic_cycle_r2": r2_score(predicted_cycle_array, harmonic_cycle_array),
        "measured_dynamic_circular_rmse_rad": circular_rmse(
            predicted_cycle_array, measured_cycle_array
        ),
        "measured_dynamic_circular_r2": circular_r2_score(
            predicted_cycle_array, measured_cycle_array
        ),
        "harmonic_representation_circular_rmse_rad": circular_rmse(
            representation_array, measured_cycle_array
        ),
    }
