"""Train and evaluate the provisional phase-only Experiment 5 prototype.

This module intentionally treats one acquisition condition as one sample.  It
fits all normalization statistics on the training split, keeps voltage
conditions intact across splits, and records the assumptions that make this a
prototype rather than a final scientific result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
from pathlib import Path
import random
import re
import time
from typing import Iterable

import numpy as np

from .baseline import RidgeHarmonicBaseline, acquisition_level_split
from .harmonics import HarmonicFit, circular_rmse, render_harmonics
from .models import ElectricalToDHM, TORCH_AVAILABLE, require_torch
from .normalization import ChannelStats, apply_channel_stats, fit_channel_stats


if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader, Dataset

    from .training import (
        evaluate_autoencoder,
        freeze_autoencoder,
        train_autoencoder_epoch,
        train_diffusion_epoch,
    )


@dataclass(frozen=True)
class PhaseConditionArrays:
    condition_id: str
    voltage_v: float
    coefficients: np.ndarray
    dc: np.ndarray
    cycle: np.ndarray
    phase_positions: np.ndarray
    electrical: np.ndarray
    metadata: np.ndarray
    phase_path: str
    electrical_path: str


@dataclass(frozen=True)
class PrototypeConfig:
    harmonics: int = 3
    stride: int = 8
    seed: int = 17
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    autoencoder_epochs: int = 40
    diffusion_epochs: int = 60
    batch_size: int = 2
    autoencoder_learning_rate: float = 1e-3
    diffusion_learning_rate: float = 2e-4
    latent_channels: int = 4
    condition_dim: int = 64
    autoencoder_base: int = 16
    denoiser_base: int = 32
    transformer_layers: int = 1
    attention_heads: int = 4
    diffusion_timesteps: int = 400
    sample_steps: int = 30
    early_stopping_patience: int = 15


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


def _condition_sort_key(condition_id: str) -> tuple[str, float]:
    match = re.fullmatch(r"(M\d+)_([0-9]+(?:\.[0-9]+)?)V", condition_id)
    if match is None:
        return condition_id, float("inf")
    return match.group(1), float(match.group(2))


def discover_phase_conditions(
    artifact_directory: str | Path,
    *,
    harmonics: int = 3,
    stride: int = 8,
) -> list[PhaseConditionArrays]:
    """Load paired prepared phase/electrical artifacts in numeric voltage order."""

    directory = Path(artifact_directory)
    suffix = f"_phase_h{harmonics}_stride{stride}.npz"
    phase_paths = sorted(path for path in directory.glob("M*.npz") if path.name.endswith(suffix))
    records: list[PhaseConditionArrays] = []
    for phase_path in phase_paths:
        condition_id = phase_path.name[: -len(suffix)]
        electrical_path = directory / f"{condition_id}_electrical.npz"
        if not electrical_path.exists():
            raise FileNotFoundError(f"missing electrical artifact for {condition_id}: {electrical_path}")
        with np.load(phase_path, allow_pickle=False) as phase:
            coefficients = phase["coefficients"].astype(np.float32)
            dc = phase["dc"].astype(np.float32)
            cycle = phase["cycle"].astype(np.float32)
            phase_positions = phase["phase_positions_rad"].astype(np.float32)
        with np.load(electrical_path, allow_pickle=False) as electrical:
            repeats = electrical["sweep_xy"].astype(np.float32)
            waveform = repeats.mean(axis=0, dtype=np.float64).astype(np.float32)
            voltage = float(electrical["voltage_v"])
            drive_frequency = float(electrical["drive_frequency_hz"])
            summary_names = electrical["summary_names"].tolist()
            summary = dict(zip(summary_names, electrical["summary_features"].tolist()))
        metadata = np.asarray(
            [voltage, drive_frequency, *(float(summary[name]) for name in METADATA_NAMES[2:])],
            dtype=np.float32,
        )
        if coefficients.shape[0] != 2 * harmonics:
            raise ValueError(
                f"{phase_path} has {coefficients.shape[0]} coefficient channels; "
                f"expected {2 * harmonics}"
            )
        records.append(
            PhaseConditionArrays(
                condition_id=condition_id,
                voltage_v=voltage,
                coefficients=coefficients,
                dc=dc,
                cycle=cycle,
                phase_positions=phase_positions,
                electrical=waveform,
                metadata=metadata,
                phase_path=str(phase_path.resolve()),
                electrical_path=str(electrical_path.resolve()),
            )
        )
    records.sort(key=lambda record: _condition_sort_key(record.condition_id))
    if len(records) < 5:
        raise ValueError(
            f"only {len(records)} paired conditions were found in {directory}; "
            "prepare all voltage conditions before training"
        )
    shapes = {
        (record.coefficients.shape, record.electrical.shape, record.phase_positions.shape)
        for record in records
    }
    if len(shapes) != 1:
        raise ValueError(f"prepared condition shapes are inconsistent: {sorted(shapes)}")
    return records


def _invert_channel_stats(array: np.ndarray, stats: ChannelStats) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    axis = stats.channel_axis if stats.channel_axis >= 0 else values.ndim + stats.channel_axis
    shape = [1] * values.ndim
    shape[axis] = len(stats.mean)
    mean = np.asarray(stats.mean, dtype=np.float32).reshape(shape)
    std = np.asarray(stats.std, dtype=np.float32).reshape(shape)
    return values * std + mean


def _fit_metadata_stats(records: Iterable[PhaseConditionArrays]) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack([record.metadata for record in records], axis=0).astype(np.float64)
    mean = values.mean(axis=0)
    std = np.maximum(values.std(axis=0), 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


if TORCH_AVAILABLE:

    class _NormalizedConditionDataset(Dataset):
        def __init__(
            self,
            records: list[PhaseConditionArrays],
            target_stats: ChannelStats,
            electrical_stats: ChannelStats,
            metadata_mean: np.ndarray,
            metadata_std: np.ndarray,
        ) -> None:
            self.records = records
            self.target_stats = target_stats
            self.electrical_stats = electrical_stats
            self.metadata_mean = metadata_mean
            self.metadata_std = metadata_std

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> dict[str, object]:
            record = self.records[index]
            target = apply_channel_stats(record.coefficients, self.target_stats)
            electrical = apply_channel_stats(record.electrical, self.electrical_stats)
            metadata = (record.metadata - self.metadata_mean) / self.metadata_std
            return {
                "condition_id": record.condition_id,
                "target": torch.from_numpy(target),
                "electrical": torch.from_numpy(electrical),
                "metadata": torch.from_numpy(metadata.astype(np.float32)),
                "reference": torch.empty(0, dtype=torch.float32),
                "phase_positions": torch.from_numpy(record.phase_positions),
            }


def _records_for_ids(
    records: list[PhaseConditionArrays], condition_ids: list[str]
) -> list[PhaseConditionArrays]:
    by_id = {record.condition_id: record for record in records}
    return [by_id[condition_id] for condition_id in condition_ids]


def _model_metrics(
    prediction: np.ndarray,
    record: PhaseConditionArrays,
    *,
    harmonics: int,
) -> dict[str, float]:
    target = record.coefficients
    difference = prediction.astype(np.float64) - target.astype(np.float64)
    predicted_fit = HarmonicFit(record.dc, prediction, float("nan"), harmonics)
    target_fit = HarmonicFit(record.dc, target, float("nan"), harmonics)
    predicted_cycle = render_harmonics(predicted_fit, record.phase_positions)
    target_harmonic_cycle = render_harmonics(target_fit, record.phase_positions)
    return {
        "coefficient_mae_rad": float(np.mean(np.abs(difference))),
        "coefficient_rmse_rad": float(np.sqrt(np.mean(np.square(difference)))),
        "dynamic_cycle_circular_rmse_rad": circular_rmse(
            predicted_cycle, target_harmonic_cycle
        ),
        "measured_cycle_circular_rmse_rad": circular_rmse(predicted_cycle, record.cycle),
        "harmonic_representation_rmse_rad": circular_rmse(target_harmonic_cycle, record.cycle),
    }


def _aggregate_metrics(rows: list[dict[str, object]]) -> dict[str, dict[str, dict[str, float]]]:
    result: dict[str, dict[str, dict[str, float]]] = {}
    numeric_names = (
        "coefficient_mae_rad",
        "coefficient_rmse_rad",
        "dynamic_cycle_circular_rmse_rad",
        "measured_cycle_circular_rmse_rad",
        "harmonic_representation_rmse_rad",
    )
    for split in sorted({str(row["split"]) for row in rows}):
        result[split] = {}
        for model_name in sorted(
            {str(row["model"]) for row in rows if str(row["split"]) == split}
        ):
            selected = [
                row
                for row in rows
                if str(row["split"]) == split and str(row["model"]) == model_name
            ]
            result[split][model_name] = {
                name: float(np.mean([float(row[name]) for row in selected]))
                for name in numeric_names
            }
    return result


def _evaluate_diffusion_loss(model, loader, device, seed: int) -> float:
    model.condition.eval()
    model.diffusion.eval()
    total = 0.0
    samples = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            target = batch["target"].to(device)
            electrical = batch["electrical"].to(device)
            metadata = batch["metadata"].to(device)
            latent = model.autoencoder.encode(target)
            batch_size = latent.shape[0]
            timesteps = torch.linspace(
                model.diffusion.timesteps // 5,
                4 * model.diffusion.timesteps // 5,
                batch_size,
                device=device,
            ).long()
            generator = torch.Generator(device=device).manual_seed(seed + batch_index)
            noise = torch.randn(latent.shape, generator=generator, device=device)
            noisy, target_velocity = model.diffusion.q_sample(latent, timesteps, noise)
            tokens = model.condition(electrical, metadata, None)
            prediction = model.diffusion.denoiser(noisy, timesteps, tokens)
            loss = functional.mse_loss(prediction, target_velocity)
            total += float(loss) * batch_size
            samples += batch_size
    return total / max(samples, 1)


def train_phase_prototype(
    artifact_directory: str | Path,
    output_directory: str | Path,
    *,
    config: PrototypeConfig | None = None,
    device_name: str = "auto",
) -> dict[str, object]:
    """Train ridge, harmonic-autoencoder, and phase-only latent-diffusion prototypes."""

    require_torch()
    config = config or PrototypeConfig()
    artifact_directory = Path(artifact_directory)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    prediction_directory = output_directory / "predictions"
    prediction_directory.mkdir(parents=True, exist_ok=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    records = discover_phase_conditions(
        artifact_directory,
        harmonics=config.harmonics,
        stride=config.stride,
    )
    condition_ids = [record.condition_id for record in records]
    split = acquisition_level_split(
        condition_ids,
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
    )
    train_records = _records_for_ids(records, split["train"])
    validation_records = _records_for_ids(records, split["validation"])
    test_records = _records_for_ids(records, split["test"])

    target_stats = fit_channel_stats(
        (record.coefficients for record in train_records), channel_axis=0
    )
    electrical_stats = fit_channel_stats(
        (record.electrical for record in train_records), channel_axis=0
    )
    metadata_mean, metadata_std = _fit_metadata_stats(train_records)
    target_stats.save(output_directory / "target_stats.json")
    electrical_stats.save(output_directory / "electrical_stats.json")
    (output_directory / "metadata_stats.json").write_text(
        json.dumps(
            {
                "names": METADATA_NAMES,
                "mean": metadata_mean.tolist(),
                "std": metadata_std.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_directory / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    ridge_features = np.stack([record.metadata for record in records])
    ridge_targets = np.stack([record.coefficients for record in records])
    record_index = {record.condition_id: index for index, record in enumerate(records)}
    train_index = [record_index[name] for name in split["train"]]
    validation_index = [record_index[name] for name in split["validation"]]
    ridge_candidates: list[dict[str, float]] = []
    best_ridge = None
    best_ridge_validation = float("inf")
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        candidate = RidgeHarmonicBaseline(alpha=alpha).fit(
            ridge_features[train_index], ridge_targets[train_index]
        )
        validation_prediction = candidate.predict(ridge_features[validation_index])
        validation_rmse = float(
            np.sqrt(
                np.mean(
                    np.square(
                        validation_prediction.astype(np.float64)
                        - ridge_targets[validation_index].astype(np.float64)
                    )
                )
            )
        )
        ridge_candidates.append({"alpha": alpha, "validation_rmse_rad": validation_rmse})
        if validation_rmse < best_ridge_validation:
            best_ridge_validation = validation_rmse
            best_ridge = candidate
    assert best_ridge is not None
    best_ridge.save(output_directory / "ridge_baseline.npz")

    train_dataset = _NormalizedConditionDataset(
        train_records, target_stats, electrical_stats, metadata_mean, metadata_std
    )
    validation_dataset = _NormalizedConditionDataset(
        validation_records, target_stats, electrical_stats, metadata_mean, metadata_std
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(config.batch_size, len(train_dataset)),
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=min(config.batch_size, len(validation_dataset)),
        shuffle=False,
    )

    model_config = {
        "map_channels": 2 * config.harmonics,
        "electrical_channels": records[0].electrical.shape[0],
        "metadata_features": len(METADATA_NAMES),
        "latent_channels": config.latent_channels,
        "condition_dim": config.condition_dim,
        "diffusion_timesteps": config.diffusion_timesteps,
        "autoencoder_base": config.autoencoder_base,
        "denoiser_base": config.denoiser_base,
        "transformer_layers": config.transformer_layers,
        "attention_heads": config.attention_heads,
    }
    model = ElectricalToDHM(**model_config).to(device)
    parameter_counts = {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "autoencoder": sum(parameter.numel() for parameter in model.autoencoder.parameters()),
        "condition": sum(parameter.numel() for parameter in model.condition.parameters()),
        "diffusion": sum(parameter.numel() for parameter in model.diffusion.parameters()),
    }

    history: dict[str, list[dict[str, float]]] = {"autoencoder": [], "diffusion": []}
    start_time = time.perf_counter()
    autoencoder_optimizer = torch.optim.AdamW(
        model.autoencoder.parameters(),
        lr=config.autoencoder_learning_rate,
        weight_decay=1e-4,
    )
    best_autoencoder_state = copy.deepcopy(model.autoencoder.state_dict())
    best_autoencoder_validation = float("inf")
    stale_epochs = 0
    for epoch in range(1, config.autoencoder_epochs + 1):
        train_loss = train_autoencoder_epoch(model, train_loader, autoencoder_optimizer, device)
        validation_loss = evaluate_autoencoder(model, validation_loader, device)
        history["autoencoder"].append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        if validation_loss < best_autoencoder_validation - 1e-6:
            best_autoencoder_validation = validation_loss
            best_autoencoder_state = copy.deepcopy(model.autoencoder.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"autoencoder epoch {epoch}/{config.autoencoder_epochs}: "
                f"train={train_loss:.6f} validation={validation_loss:.6f}",
                flush=True,
            )
        if stale_epochs >= config.early_stopping_patience:
            print(f"autoencoder early stop at epoch {epoch}", flush=True)
            break
    model.autoencoder.load_state_dict(best_autoencoder_state)

    freeze_autoencoder(model)
    diffusion_parameters = list(model.condition.parameters()) + list(model.diffusion.parameters())
    diffusion_optimizer = torch.optim.AdamW(
        diffusion_parameters,
        lr=config.diffusion_learning_rate,
        weight_decay=1e-4,
    )
    best_condition_state = copy.deepcopy(model.condition.state_dict())
    best_diffusion_state = copy.deepcopy(model.diffusion.state_dict())
    best_diffusion_validation = float("inf")
    stale_epochs = 0
    for epoch in range(1, config.diffusion_epochs + 1):
        train_loss = train_diffusion_epoch(model, train_loader, diffusion_optimizer, device)
        validation_loss = _evaluate_diffusion_loss(
            model, validation_loader, device, config.seed + 10_000
        )
        history["diffusion"].append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        if validation_loss < best_diffusion_validation - 1e-6:
            best_diffusion_validation = validation_loss
            best_condition_state = copy.deepcopy(model.condition.state_dict())
            best_diffusion_state = copy.deepcopy(model.diffusion.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"diffusion epoch {epoch}/{config.diffusion_epochs}: "
                f"train={train_loss:.6f} validation={validation_loss:.6f}",
                flush=True,
            )
        if stale_epochs >= config.early_stopping_patience:
            print(f"diffusion early stop at epoch {epoch}", flush=True)
            break
    model.condition.load_state_dict(best_condition_state)
    model.diffusion.load_state_dict(best_diffusion_state)
    model.eval()

    rows: list[dict[str, object]] = []
    split_by_condition = {
        condition_id: split_name
        for split_name, names in split.items()
        for condition_id in names
    }
    ridge_prediction = best_ridge.predict(ridge_features)
    for record, prediction in zip(records, ridge_prediction):
        rows.append(
            {
                "condition_id": record.condition_id,
                "voltage_v": record.voltage_v,
                "split": split_by_condition[record.condition_id],
                "model": "ridge",
                **_model_metrics(prediction, record, harmonics=config.harmonics),
            }
        )

    evaluated_records = validation_records + test_records
    for record in evaluated_records:
        normalized_target = apply_channel_stats(record.coefficients, target_stats)
        target_tensor = torch.from_numpy(normalized_target[None]).to(device)
        with torch.no_grad():
            reconstructed = model.autoencoder(target_tensor)[0].cpu().numpy()
        reconstructed = _invert_channel_stats(reconstructed, target_stats)
        rows.append(
            {
                "condition_id": record.condition_id,
                "voltage_v": record.voltage_v,
                "split": split_by_condition[record.condition_id],
                "model": "autoencoder",
                **_model_metrics(reconstructed, record, harmonics=config.harmonics),
            }
        )

        electrical = apply_channel_stats(record.electrical, electrical_stats)
        metadata = (record.metadata - metadata_mean) / metadata_std
        electrical_tensor = torch.from_numpy(electrical[None]).to(device)
        metadata_tensor = torch.from_numpy(metadata.astype(np.float32)[None]).to(device)
        latent_shape = tuple(model.autoencoder.encode(target_tensor).shape[1:])
        torch.manual_seed(config.seed + int(round(record.voltage_v * 100)))
        with torch.no_grad():
            generated = model.generate(
                electrical_tensor,
                metadata_tensor,
                latent_shape,
                reference=None,
                steps=config.sample_steps,
            )[0].cpu().numpy()
        generated = _invert_channel_stats(generated, target_stats)
        rows.append(
            {
                "condition_id": record.condition_id,
                "voltage_v": record.voltage_v,
                "split": split_by_condition[record.condition_id],
                "model": "latent_diffusion",
                **_model_metrics(generated, record, harmonics=config.harmonics),
            }
        )
        np.savez_compressed(
            prediction_directory / f"{record.condition_id}_predictions.npz",
            target_coefficients=record.coefficients,
            ridge_coefficients=ridge_prediction[record_index[record.condition_id]],
            autoencoder_coefficients=reconstructed,
            latent_diffusion_coefficients=generated,
            dc=record.dc,
            phase_positions_rad=record.phase_positions,
            measured_cycle=record.cycle,
        )

    aggregate = _aggregate_metrics(rows)
    elapsed_seconds = time.perf_counter() - start_time
    checkpoint = {
        "format_version": 1,
        "prototype_config": asdict(config),
        "model_config": model_config,
        "model_state_dict": model.state_dict(),
        "split": split,
        "metadata_names": METADATA_NAMES,
        "metadata_mean": metadata_mean,
        "metadata_std": metadata_std,
        "target_stats": asdict(target_stats),
        "electrical_stats": asdict(electrical_stats),
        "assumptions": [
            "phase-only training because no intensity maps are available",
            "uniform phase positions because stroboscopic timestamps are missing",
            "drive frequency is read from prepared electrical artifacts; pairing evidence is recorded in the preprocessing run configuration",
            "no image registration or validated membrane mask",
            "DC phase is not predicted; evaluation reuses the measured DC map",
        ],
    }
    torch.save(checkpoint, output_directory / "phase_latent_diffusion.pt")
    (output_directory / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    result: dict[str, object] = {
        "status": "provisional_phase_only_prototype",
        "device": str(device),
        "elapsed_seconds": elapsed_seconds,
        "condition_count": len(records),
        "split": split,
        "config": asdict(config),
        "parameter_counts": parameter_counts,
        "ridge_selection": {
            "candidates": ridge_candidates,
            "selected_alpha": best_ridge.alpha,
        },
        "best_validation_losses": {
            "autoencoder": best_autoencoder_validation,
            "diffusion": best_diffusion_validation,
        },
        "per_condition_metrics": rows,
        "aggregate_metrics": aggregate,
        "artifacts": {
            "checkpoint": str((output_directory / "phase_latent_diffusion.pt").resolve()),
            "ridge": str((output_directory / "ridge_baseline.npz").resolve()),
            "history": str((output_directory / "training_history.json").resolve()),
            "predictions": str(prediction_directory.resolve()),
        },
        "limitations": checkpoint["assumptions"],
    }
    (output_directory / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
