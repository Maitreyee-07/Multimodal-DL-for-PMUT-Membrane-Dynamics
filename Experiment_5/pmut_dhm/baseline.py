"""Small-data deterministic baseline for electrical-to-harmonic prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RidgeHarmonicBaseline:
    """Multi-output ridge regression over flattened harmonic coefficient maps."""

    alpha: float = 1.0
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    weights: np.ndarray | None = None
    target_shape: tuple[int, ...] | None = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "RidgeHarmonicBaseline":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or y.shape[0] != x.shape[0]:
            raise ValueError("features must be [sample, feature] and targets must share samples")
        if x.shape[0] < 2:
            raise ValueError("at least two acquisition conditions are required")
        self.target_shape = y.shape[1:]
        flat_targets = y.reshape(y.shape[0], -1)
        self.feature_mean = x.mean(axis=0)
        self.feature_std = np.maximum(x.std(axis=0), 1e-8)
        normalized = (x - self.feature_mean) / self.feature_std
        design = np.column_stack((np.ones(len(normalized)), normalized))
        penalty = np.eye(design.shape[1], dtype=np.float64) * self.alpha
        penalty[0, 0] = 0.0
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ flat_targets)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if any(value is None for value in (self.feature_mean, self.feature_std, self.weights)):
            raise RuntimeError("baseline has not been fitted")
        x = np.asarray(features, dtype=np.float64)
        one_sample = x.ndim == 1
        if one_sample:
            x = x[None, :]
        normalized = (x - self.feature_mean) / self.feature_std
        design = np.column_stack((np.ones(len(normalized)), normalized))
        prediction = design @ self.weights
        shaped = prediction.reshape((len(x), *self.target_shape)).astype(np.float32)
        return shaped[0] if one_sample else shaped

    def save(self, path: str | Path) -> Path:
        if any(value is None for value in (self.feature_mean, self.feature_std, self.weights)):
            raise RuntimeError("baseline has not been fitted")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            alpha=np.asarray(self.alpha),
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            weights=self.weights,
            target_shape=np.asarray(self.target_shape, dtype=np.int64),
        )
        return destination


def acquisition_level_split(
    condition_ids: list[str],
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.2,
    seed: int = 17,
) -> dict[str, list[str]]:
    """Split whole conditions; frames can never cross split boundaries."""

    if not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("split fractions must be in [0, 1)")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must sum to less than 1")
    unique = sorted(set(condition_ids))
    if len(unique) != len(condition_ids):
        raise ValueError("condition_ids must be unique acquisition identifiers")
    rng = np.random.default_rng(seed)
    shuffled = [unique[index] for index in rng.permutation(len(unique))]
    test_count = int(round(len(shuffled) * test_fraction))
    validation_count = int(round(len(shuffled) * validation_fraction))
    if len(shuffled) >= 3 and test_fraction > 0:
        test_count = max(test_count, 1)
    if len(shuffled) >= 3 and validation_fraction > 0:
        validation_count = max(validation_count, 1)
    while test_count + validation_count >= len(shuffled):
        if test_count >= validation_count and test_count > 0:
            test_count -= 1
        elif validation_count > 0:
            validation_count -= 1
    return {
        "train": shuffled[test_count + validation_count :],
        "validation": shuffled[test_count : test_count + validation_count],
        "test": shuffled[:test_count],
    }
