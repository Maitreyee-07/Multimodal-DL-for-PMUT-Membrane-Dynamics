"""Translation registration on the existing DHM pixel grid.

This module intentionally does not convert pixels to lateral physical units.  It
defines a reproducible common array coordinate system whose origin and spacing are
the pixels of one declared reference acquisition.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .preprocessing import PreparedMaps


def _registration_signature(dc_phase: np.ndarray) -> np.ndarray:
    """Build a wrap-safe static texture image from a DC phase map."""

    phase = np.asarray(dc_phase, dtype=np.float64)
    real = np.cos(phase)
    imaginary = np.sin(phase)
    gradients = [*np.gradient(real), *np.gradient(imaginary)]
    signature = np.sqrt(sum(np.square(item) for item in gradients))
    signature -= np.mean(signature)
    window = np.outer(np.hanning(signature.shape[0]), np.hanning(signature.shape[1]))
    return signature * window


def apply_integer_translation(values: np.ndarray, shift_yx: tuple[int, int]) -> np.ndarray:
    """Translate the last two axes, filling uncovered borders by reflection."""

    array = np.asarray(values)
    if array.ndim < 2:
        raise ValueError("Registration input must have at least two dimensions")
    dy, dx = (int(shift_yx[0]), int(shift_yx[1]))
    if dy == 0 and dx == 0:
        return np.array(array, copy=True)
    py, px = abs(dy), abs(dx)
    padding = [(0, 0)] * (array.ndim - 2) + [(py, py), (px, px)]
    padded = np.pad(array, padding, mode="reflect")
    y0 = py - dy
    x0 = px - dx
    return np.array(padded[..., y0 : y0 + array.shape[-2], x0 : x0 + array.shape[-1]], copy=True)


def estimate_integer_translation(
    reference_dc: np.ndarray,
    moving_dc: np.ndarray,
    *,
    max_shift_pixels: int = 12,
) -> tuple[tuple[int, int], float]:
    """Estimate the integer translation that aligns ``moving_dc`` to the reference."""

    reference = _registration_signature(reference_dc)
    moving = _registration_signature(moving_dc)
    if reference.shape != moving.shape:
        raise ValueError("Registration maps must have matching shapes")
    cross_power = np.fft.fft2(reference) * np.conj(np.fft.fft2(moving))
    magnitude = np.abs(cross_power)
    cross_power /= np.maximum(magnitude, np.finfo(np.float64).eps)
    correlation = np.abs(np.fft.ifft2(cross_power))
    height, width = reference.shape
    allowed = np.zeros_like(correlation, dtype=bool)
    for dy in range(-max_shift_pixels, max_shift_pixels + 1):
        for dx in range(-max_shift_pixels, max_shift_pixels + 1):
            allowed[dy % height, dx % width] = True
    restricted = np.where(allowed, correlation, -np.inf)
    peak = np.unravel_index(int(np.argmax(restricted)), restricted.shape)
    dy = int(peak[0] if peak[0] <= height // 2 else peak[0] - height)
    dx = int(peak[1] if peak[1] <= width // 2 else peak[1] - width)

    aligned = apply_integer_translation(moving, (dy, dx))
    ref_flat = reference.ravel()
    aligned_flat = aligned.ravel()
    denominator = float(np.linalg.norm(ref_flat) * np.linalg.norm(aligned_flat))
    score = float(np.dot(ref_flat, aligned_flat) / denominator) if denominator > 0 else 0.0
    return (dy, dx), score


def register_prepared_maps(
    prepared: PreparedMaps,
    reference_dc: np.ndarray,
    *,
    max_shift_pixels: int = 12,
) -> tuple[PreparedMaps, dict[str, object]]:
    shift, score = estimate_integer_translation(
        reference_dc, prepared.fit.dc, max_shift_pixels=max_shift_pixels
    )
    fit = replace(
        prepared.fit,
        dc=apply_integer_translation(prepared.fit.dc, shift).astype(np.float32),
        coefficients=apply_integer_translation(prepared.fit.coefficients, shift).astype(np.float32),
    )
    registered = replace(
        prepared,
        cycle=apply_integer_translation(prepared.cycle, shift).astype(np.float32),
        fit=fit,
        repeat_coherence=(
            None
            if prepared.repeat_coherence is None
            else apply_integer_translation(prepared.repeat_coherence, shift).astype(np.float32)
        ),
    )
    return registered, {
        "method": "integer_translation_phase_correlation_on_wrap_safe_dc_gradient",
        "shift_y_pixels": int(shift[0]),
        "shift_x_pixels": int(shift[1]),
        "similarity_after_registration": score,
        "border_fill": "reflection",
        "lateral_pixel_scale": None,
        "coordinate_units": "downsampled_pixels",
    }
