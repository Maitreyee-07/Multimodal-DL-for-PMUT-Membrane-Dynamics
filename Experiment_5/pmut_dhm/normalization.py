"""Leakage-safe normalizers for electrical and optical tensors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ChannelStats:
    mean: list[float]
    std: list[float]
    channel_axis: int
    transform: str = "identity"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChannelStats":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def phase_to_unit_channels(phase_radians: np.ndarray) -> np.ndarray:
    phase = np.asarray(phase_radians)
    return np.stack((np.cos(phase), np.sin(phase)), axis=0).astype(np.float32)


def intensity_log1p(intensity: np.ndarray) -> np.ndarray:
    values = np.asarray(intensity)
    if np.nanmin(values) < 0:
        raise ValueError("intensity contains negative values; confirm the DHM intensity encoding")
    return np.log1p(values).astype(np.float32)


def fit_channel_stats(
    training_arrays: Iterable[np.ndarray],
    *,
    channel_axis: int = 0,
    epsilon: float = 1e-6,
    transform: str = "identity",
) -> ChannelStats:
    """Fit mean/std from training acquisitions only using stable accumulators."""

    sums = None
    sums_sq = None
    count = 0
    for array in training_arrays:
        values = np.asarray(array, dtype=np.float64)
        axis = channel_axis if channel_axis >= 0 else values.ndim + channel_axis
        reduce_axes = tuple(i for i in range(values.ndim) if i != axis)
        current_sum = values.sum(axis=reduce_axes)
        current_sq = np.square(values).sum(axis=reduce_axes)
        current_count = int(np.prod([values.shape[i] for i in reduce_axes]))
        sums = current_sum if sums is None else sums + current_sum
        sums_sq = current_sq if sums_sq is None else sums_sq + current_sq
        count += current_count
    if count == 0 or sums is None or sums_sq is None:
        raise ValueError("no training arrays were supplied")
    mean = sums / count
    variance = np.maximum(sums_sq / count - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(variance), epsilon)
    return ChannelStats(mean.tolist(), std.tolist(), channel_axis, transform)


def apply_channel_stats(array: np.ndarray, stats: ChannelStats) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    axis = stats.channel_axis if stats.channel_axis >= 0 else values.ndim + stats.channel_axis
    shape = [1] * values.ndim
    shape[axis] = len(stats.mean)
    mean = np.asarray(stats.mean, dtype=np.float32).reshape(shape)
    std = np.asarray(stats.std, dtype=np.float32).reshape(shape)
    return (values - mean) / std
