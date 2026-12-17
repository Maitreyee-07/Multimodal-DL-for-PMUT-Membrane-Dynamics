"""Acquisition-level loading and normalization for Dataset 1/M1 artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np


METADATA_NAMES = (
    "voltage_v",
    "drive_frequency_hz",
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


@dataclass(frozen=True)
class Acquisition:
    condition_id: str
    voltage_v: float
    electrical: np.ndarray
    metadata: np.ndarray
    coefficients: np.ndarray
    dc: np.ndarray
    measured_cycle: np.ndarray
    phase_positions: np.ndarray
    electrical_path: str
    phase_path: str
    mode: str = "M1"
    group_id: str = ""
    device_id: str = "unspecified"
    session_id: str = "unspecified"
    repetition_id: str = "unspecified"
    preprocessing_version: str = "legacy"
    voltage_convention: str = "unspecified"
    detuning_hz: np.ndarray | None = None
    physical_mask: np.ndarray | None = None
    optical_mask: np.ndarray | None = None
    mask_provenance: str = "full_field"

    @property
    def mask(self) -> np.ndarray:
        result = np.ones(self.coefficients.shape[-2:], dtype=bool)
        for value in (self.physical_mask, self.optical_mask):
            if value is not None:
                result &= value
        return result


@dataclass(frozen=True)
class NormalizationStats:
    electrical_mean: np.ndarray
    electrical_std: np.ndarray
    metadata_mean: np.ndarray
    metadata_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray

    def normalize_electrical(self, values: np.ndarray) -> np.ndarray:
        return (values - self.electrical_mean[:, None]) / self.electrical_std[:, None]

    def normalize_metadata(self, values: np.ndarray) -> np.ndarray:
        return (values - self.metadata_mean) / self.metadata_std

    def normalize_target(self, values: np.ndarray) -> np.ndarray:
        return (values - self.target_mean[:, None, None]) / self.target_std[:, None, None]

    def denormalize_target(self, values: np.ndarray) -> np.ndarray:
        return values * self.target_std[:, None, None] + self.target_mean[:, None, None]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "metadata_names": list(METADATA_NAMES),
            "electrical_mean": self.electrical_mean.tolist(),
            "electrical_std": self.electrical_std.tolist(),
            "metadata_mean": self.metadata_mean.tolist(),
            "metadata_std": self.metadata_std.tolist(),
            "target_mean": self.target_mean.tolist(),
            "target_std": self.target_std.tolist(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_json_dict(cls, payload: dict) -> "NormalizationStats":
        if payload.get("metadata_names") != list(METADATA_NAMES):
            raise ValueError("Checkpoint metadata feature order is incompatible")
        names = ("electrical_mean", "electrical_std", "metadata_mean", "metadata_std",
                 "target_mean", "target_std")
        values = {name: np.asarray(payload[name], dtype=np.float32) for name in names}
        for name, value in values.items():
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"Invalid normalization: {name}")
            if name.endswith("std") and np.any(value <= 0):
                raise ValueError(f"Nonpositive normalization: {name}")
        if values["electrical_mean"].shape != (2,) or values["metadata_mean"].shape != (11,):
            raise ValueError("Invalid normalization feature dimensions")
        for prefix in ("electrical", "metadata", "target"):
            if values[prefix + "_mean"].shape != values[prefix + "_std"].shape:
                raise ValueError("Normalization mean/std shape mismatch")
        return cls(**values)


def _condition_sort_key(condition_id: str) -> tuple[int, float]:
    match = re.fullmatch(r"M(\d+)_([0-9]+(?:\.[0-9]+)?)V", condition_id)
    if match is None:
        return (10_000, float("inf"))
    return (int(match.group(1)), float(match.group(2)))


def load_acquisitions(
    artifact_directory: str | Path,
    *,
    mode: str = "M1",
    harmonics: int = 3,
    stride: int = 8,
    manifest: str | Path | None = None,
) -> list[Acquisition]:
    """Load complete paired conditions; individual DHM frames are never samples."""

    if manifest is not None:
        from .manifest import load_manifest
        return load_manifest(manifest, mode=mode, harmonics=harmonics)
    if mode == "all":
        raise ValueError("Selecting all modes requires an acquisition manifest")
    root = Path(artifact_directory)
    phase_suffix = f"_phase_h{harmonics}_stride{stride}.npz"
    phase_paths = sorted(root.glob(f"{mode}_*V{phase_suffix}"))
    records: list[Acquisition] = []
    for phase_path in phase_paths:
        condition_id = phase_path.name[: -len(phase_suffix)]
        electrical_path = root / f"{condition_id}_electrical.npz"
        if not electrical_path.exists():
            raise FileNotFoundError(
                f"Missing paired electrical artifact for {condition_id}: {electrical_path}"
            )
        with np.load(phase_path, allow_pickle=False) as phase:
            coefficients = phase["coefficients"].astype(np.float32)
            dc = phase["dc"].astype(np.float32)
            measured_cycle = phase["cycle"].astype(np.float32)
            phase_positions = phase["phase_positions_rad"].astype(np.float32)
        from .manifest import load_electrical
        waveform, metadata, grid = load_electrical(electrical_path)
        voltage_v = float(metadata[0])
        expected_map_shape = (2 * harmonics, 100, 100)
        if coefficients.shape != expected_map_shape:
            raise ValueError(
                f"{condition_id} target shape is {coefficients.shape}; expected {expected_map_shape}"
            )
        if waveform.shape != (2, 512):
            raise ValueError(
                f"{condition_id} electrical shape is {waveform.shape}; expected (2, 512)"
            )
        if measured_cycle.shape[1:] != coefficients.shape[1:]:
            raise ValueError(f"{condition_id} cycle and coefficient map sizes do not match")
        records.append(
            Acquisition(
                condition_id=condition_id,
                voltage_v=voltage_v,
                electrical=waveform,
                metadata=metadata,
                coefficients=coefficients,
                dc=dc,
                measured_cycle=measured_cycle,
                phase_positions=phase_positions,
                electrical_path=str(electrical_path.resolve()),
                phase_path=str(phase_path.resolve()),
                mode=mode,
                group_id=condition_id,
                detuning_hz=grid,
            )
        )
    records.sort(key=lambda item: _condition_sort_key(item.condition_id))
    if len(records) < 5:
        raise ValueError(
            f"Found only {len(records)} paired {mode} conditions in {root}; at least five are required"
        )
    shapes = {
        (record.electrical.shape, record.coefficients.shape, record.measured_cycle.shape)
        for record in records
    }
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent acquisition shapes: {sorted(shapes)}")
    from .manifest import validate_records
    validate_records(records)
    return records


def default_m1_split(records: Iterable[Acquisition]) -> dict[str, list[str]]:
    """Fixed acquisition-level split used for comparable M1 experiments."""

    records = list(records)
    available = {record.condition_id for record in records}
    requested = {
        "train": ["M1_2V", "M1_3V", "M1_5V", "M1_6V", "M1_8V", "M1_9V"],
        "validation": ["M1_1V", "M1_7V"],
        "test": ["M1_4V", "M1_10V"],
    }
    expected = {item for values in requested.values() for item in values}
    if expected == available:
        return requested

    from .splits import grouped_default_split
    return grouped_default_split(list(records))


def records_for_ids(records: Iterable[Acquisition], condition_ids: Iterable[str]) -> list[Acquisition]:
    by_id = {record.condition_id: record for record in records}
    return [by_id[condition_id] for condition_id in condition_ids]


def fit_normalization(records: Iterable[Acquisition]) -> NormalizationStats:
    """Fit every statistic on training acquisitions only."""

    selected = list(records)
    if not selected:
        raise ValueError("Cannot fit normalization without training acquisitions")
    electrical = np.stack([record.electrical for record in selected]).astype(np.float64)
    metadata = np.stack([record.metadata for record in selected]).astype(np.float64)
    targets = np.concatenate([record.coefficients[:, record.mask] for record in selected], axis=1).astype(np.float64)
    epsilon = 1e-6
    return NormalizationStats(
        electrical_mean=electrical.mean(axis=(0, 2)).astype(np.float32),
        electrical_std=np.maximum(electrical.std(axis=(0, 2)), epsilon).astype(np.float32),
        metadata_mean=metadata.mean(axis=0).astype(np.float32),
        metadata_std=np.maximum(metadata.std(axis=0), epsilon).astype(np.float32),
        target_mean=targets.mean(axis=1).astype(np.float32),
        target_std=np.maximum(targets.std(axis=1), epsilon).astype(np.float32),
    )


def stack_normalized(
    records: Iterable[Acquisition], stats: NormalizationStats
) -> dict[str, np.ndarray]:
    selected = list(records)
    return {
        "electrical": np.stack(
            [stats.normalize_electrical(record.electrical) for record in selected]
        ).astype(np.float32),
        "metadata": np.stack(
            [stats.normalize_metadata(record.metadata) for record in selected]
        ).astype(np.float32),
        "target": np.stack(
            [np.where(record.mask[None], stats.normalize_target(record.coefficients), 0.0) for record in selected]
        ).astype(np.float32),
        "phase_positions": np.stack([record.phase_positions for record in selected]).astype(
            np.float32
        ),
        "mask": np.stack([record.mask for record in selected]),
    }
