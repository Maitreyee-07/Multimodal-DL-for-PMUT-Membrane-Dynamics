"""Train, validate, evaluate, and save the two-stage virtual microscope."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
from pathlib import Path
import random
import time
import sys
import platform
from typing import Callable

import numpy as np
import torch

from .data import (
    METADATA_NAMES,
    Acquisition,
    NormalizationStats,
    default_m1_split,
    fit_normalization,
    load_acquisitions,
    records_for_ids,
    stack_normalized,
)
from .losses import stage1_loss, virtual_microscope_loss
from .metrics import aggregate_prediction_metrics, condition_metrics
from .models import VirtualMicroscope
from .serialization import write_json


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 29
    harmonics: int = 3
    stride: int = 8
    latent_dim: int = 48
    projection_dim: int = 32
    stage1_epochs: int = 250
    stage2_epochs: int = 400
    stage1_learning_rate: float = 8e-4
    stage2_learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 45
    minimum_epochs: int = 60
    electrical_noise_std: float = 0.015
    feature_set: str = "full"
    phase_encoding: str = "raw"
    training_variant: str = "two_stage"


TRAINING_VARIANTS = ("two_stage", "no_cross_modal", "direct")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _tensor_batch(
    records: list[Acquisition], stats: NormalizationStats, device: torch.device
) -> dict[str, torch.Tensor]:
    arrays = stack_normalized(records, stats)
    return {
        name: torch.from_numpy(values).to(device)
        for name, values in arrays.items()
    }


def _float_components(components: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(value.detach().cpu()) for name, value in components.items()}


def _evaluate_loss(
    model: VirtualMicroscope,
    loss_function: Callable[[], tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[float, dict[str, float]]:
    model.eval()
    with torch.no_grad():
        loss, components = loss_function()
    return float(loss.detach().cpu()), _float_components(components)


def _train_stage(
    *,
    name: str,
    model: VirtualMicroscope,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epochs: int,
    patience: int,
    minimum_epochs: int,
    train_step: Callable[[], tuple[torch.Tensor, dict[str, torch.Tensor]]],
    validation_step: Callable[[], tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[dict[str, float]], dict[str, torch.Tensor], int, float]:
    history: list[dict[str, float]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_validation = float("inf")
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, train_components = train_step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} produced a non-finite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for group in optimizer.param_groups for parameter in group["params"]],
            max_norm=5.0,
        )
        optimizer.step()
        validation_loss, validation_components = _evaluate_loss(model, validation_step)
        scheduler.step(validation_loss)
        row: dict[str, float] = {
            "epoch": float(epoch),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        row.update({f"train_{key}": value for key, value in _float_components(train_components).items()})
        row.update({f"validation_{key}": value for key, value in validation_components.items()})
        history.append(row)

        if validation_loss < best_validation - 1e-6:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % 25 == 0:
            print(
                f"{name} epoch {epoch}/{epochs}: train={float(loss.detach()):.6f} "
                f"validation={validation_loss:.6f}",
                flush=True,
            )
        if epoch >= minimum_epochs and stale_epochs >= patience:
            print(f"{name} early-stopped at epoch {epoch}; best epoch was {best_epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    return history, best_state, best_epoch, best_validation


def _predict_coefficients(
    model: VirtualMicroscope,
    records: list[Acquisition],
    stats: NormalizationStats,
    device: torch.device,
) -> list[np.ndarray]:
    batch = _tensor_batch(records, stats, device)
    model.eval()
    with torch.no_grad():
        normalized = model.predict(batch["electrical"], batch["metadata"]).cpu().numpy()
    predictions = [stats.denormalize_target(item).astype(np.float32) for item in normalized]
    if not np.isfinite(np.stack(predictions)).all():
        raise FloatingPointError("Model produced a non-finite phase prediction")
    return predictions


def _retrieval_accuracy(
    model: VirtualMicroscope,
    records: list[Acquisition],
    stats: NormalizationStats,
    device: torch.device,
) -> float:
    batch = _tensor_batch(records, stats, device)
    model.eval()
    with torch.no_grad():
        electrical = torch.nn.functional.normalize(
            model.electrical_latent(batch["electrical"], batch["metadata"]), dim=1
        )
        dhm = torch.nn.functional.normalize(model.dhm_latent(batch["target"]), dim=1)
        best = (electrical @ dhm.T).argmax(dim=1)
        expected = torch.arange(len(records), device=device)
    return float((best == expected).float().mean().cpu())


def _save_prediction(
    output_path: Path,
    *,
    record: Acquisition,
    split_name: str,
    prediction: np.ndarray,
    metrics: dict[str, float],
    arrays: dict[str, np.ndarray | int],
) -> None:
    np.savez_compressed(
        output_path,
        condition_id=np.asarray(record.condition_id),
        split=np.asarray(split_name),
        voltage_v=np.asarray(record.voltage_v),
        predicted_coefficients=prediction,
        target_coefficients=record.coefficients,
        predicted_dynamic_cycle=arrays["predicted_cycle"],
        target_harmonic_cycle=arrays["target_harmonic_cycle"],
        measured_dynamic_cycle=arrays["measured_dynamic_cycle"],
        phase_positions_rad=record.phase_positions,
        selected_phase_index=np.asarray(arrays["selected_index"]),
        selected_map_circular_rmse_rad=np.asarray(metrics["selected_map_circular_rmse_rad"]),
        selected_map_circular_r2=np.asarray(metrics["selected_map_circular_r2"]),
        evaluation_mask=record.mask,
        mode=np.asarray(record.mode),
    )


def _write_report(output_directory: Path, metrics: dict[str, object]) -> None:
    aggregate = metrics["aggregate_metrics"]
    split = metrics["split"]
    lines = [
        "# Experiment 6: Virtual Microscope Training Results",
        "",
        "## Run status",
        "",
        "The model trained successfully and produced finite phase-map "
        "predictions. This is a phase-only feasibility experiment, not a validated general "
        "virtual microscope.",
        "",
        "## Acquisition-level split",
        "",
        f"- Train: {', '.join(split['train'])}",
        f"- Validation: {', '.join(split['validation'])}",
        f"- Test: {', '.join(split['test'])}",
        "",
        "No frames from one DHM acquisition cross split boundaries. Normalization was fitted "
        "using only the training acquisitions.",
        "",
        "## Training",
        "",
        f"- Device: {metrics['device']}",
        f"- Training variant: {metrics['config']['training_variant']}",
        f"- Parameters: {metrics['parameter_count']:,}",
        f"- Stage 1 best epoch: {metrics['training']['stage1_best_epoch']}",
        f"- Stage 2 best epoch: {metrics['training']['stage2_best_epoch']}",
        f"- Total elapsed time: {metrics['elapsed_seconds']:.1f} seconds",
        "",
        "Direct training uses coefficient, circular-phase and complex-gradient losses. "
        "Both two-stage variants first align electrical and DHM embeddings and reconstruct "
        "DHM harmonic maps. They also use latent alignment during prediction training. "
        "Only the full two-stage variant uses the Stage 2 cross-modal consistency loss.",
        "",
        "## Cross-modal retrieval",
        "",
        "| Split | After Stage 1 | After Stage 2 |",
        "|---|---:|---:|",
    ]
    for split_name in ("train", "validation", "test"):
        first = metrics['stage1_cross_modal_retrieval_accuracy'].get(split_name)
        final = metrics['final_cross_modal_retrieval_accuracy'].get(split_name)
        lines.append(
            f"| {split_name.title()} | "
            f"{f'{first:.3f}' if first is not None else 'N/A'} | "
            f"{f'{final:.3f}' if final is not None else 'N/A'} |"
        )
    lines.extend(
        [
        "",
        "Retrieval compares the shared electrical and DHM latent vectors by cosine similarity. "
        "Candidate counts depend on the split; these are diagnostic "
        "checks rather than strong statistical evidence.",
        "",
        "## Aggregate prediction metrics",
        "",
        "| Split | Coefficient RMSE (rad) | Coefficient R² | Dynamic phase RMSE (rad) | Dynamic phase R² |",
        "|---|---:|---:|---:|---:|",
        ]
    )
    for split_name in ("train", "validation", "test"):
        values = aggregate[split_name]
        lines.append(
            f"| {split_name.title()} | {values['coefficient_rmse_rad']:.4f} | "
            f"{values['coefficient_r2']:.4f} | "
            f"{values['measured_dynamic_circular_rmse_rad']:.4f} | "
            f"{values['measured_dynamic_circular_r2']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Dynamic phase RMSE is circular RMSE pooled over retained mask pixels and phase positions. Dynamic "
            "phase R² uses circular residuals in the R² numerator. A negative R² means the held-out "
            "prediction is worse than predicting the held-out target mean; it is reported rather "
            "than hidden.",
            "",
            "## Per-condition held-out results",
            "",
            "| Condition | Split | Cycle RMSE (rad) | Cycle R² | Displayed-map RMSE (rad) | Displayed-map R² |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics["per_condition"]:
        if row["split"] == "train":
            continue
        lines.append(
            f"| {row['condition_id']} | {row['split']} | "
            f"{row['measured_dynamic_circular_rmse_rad']:.4f} | "
            f"{row['measured_dynamic_circular_r2']:.4f} | "
            f"{row['selected_map_circular_rmse_rad']:.4f} | "
            f"{row['selected_map_circular_r2']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Prediction images",
            "",
            "`comparisons/` contains one figure per held-out acquisition. In every figure the "
            "original measured DHM dynamic phase map is placed directly beside the predicted map, "
            "with a third circular-error panel. `held_out_phase_comparisons.png` combines all "
            "validation and test cases. The displayed phase is selected by maximum measured "
            "spatial RMS and is scored separately from the full cycle.",
            "",
            "## Limitations",
            "",
            "- Dataset size and selected modes are recorded in metrics.json; frames and repetitions "
            "of one physical condition must not be interpreted as independent test conditions.",
            "- Only phase data are available, so no optical intensity/amplitude head was trained.",
            "- Uniform phase positions are assumed because stroboscopic timestamps are absent.",
            "- Acquisition, registration, coordinate-system, repetition-QC, and mask provenance "
            "are recorded in provenance.json when supplied by the dataset manifest.",
            "- Registration is on the stored pixel grid. No lateral physical pixel scale or "
            "displacement calibration is claimed.",
            "- The figures show dynamic phase change. Static DC phase is not predicted from the "
            "electrical input.",
            "",
        ]
    )
    (output_directory / "TRAINING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _check_output_directory(output_directory: Path) -> None:
    """Permit empty directory trees left by failed startup, but protect files."""
    if output_directory.is_symlink() or (output_directory.exists() and not output_directory.is_dir()):
        raise FileExistsError(f"Output path is not a regular directory: {output_directory}")
    if output_directory.exists() and any(
        item.is_symlink() or not item.is_dir() for item in output_directory.rglob("*")
    ):
        raise FileExistsError(f"Use a new output directory to preserve existing results: {output_directory}")


def train_virtual_microscope(
    artifact_directory: str | Path,
    output_directory: str | Path,
    *,
    config: TrainingConfig | None = None,
    device_name: str = "auto",
    create_plots: bool = True,
    mode: str = "M1",
    manifest: str | Path | None = None,
    split_override: dict | None = None,
    include_baselines: bool = True,
) -> dict[str, object]:
    config = config or TrainingConfig()
    artifact_directory = Path(artifact_directory)
    output_directory = Path(output_directory)
    _check_output_directory(output_directory)
    if config.training_variant not in TRAINING_VARIANTS:
        raise ValueError(f"Unknown training variant: {config.training_variant}")
    use_stage1 = config.training_variant != "direct"
    use_cross_modal = config.training_variant == "two_stage"
    if (use_stage1 and config.stage1_epochs < 1) or config.stage2_epochs < 1:
        raise ValueError("Each enabled training stage requires at least one epoch")
    prediction_directory = output_directory / "predictions"

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    records = load_acquisitions(
        artifact_directory, mode=mode, harmonics=config.harmonics, stride=config.stride, manifest=manifest
    )
    from .splits import validate_split
    from .manifest import provenance, file_hash
    split = validate_split(records, split_override or default_m1_split(records))
    train_records = records_for_ids(records, split["train"])
    validation_records = records_for_ids(records, split["validation"])
    test_records = records_for_ids(records, split["test"])
    stats = fit_normalization(train_records)
    if config.phase_encoding == "sincos":
        # Keep this feature in radians; the encoder performs the periodic transform.
        stats.metadata_mean[5] = 0.0
        stats.metadata_std[5] = 1.0
    for selected_mode in {r.mode for r in records}:
        if not any(r.mode == selected_mode for r in train_records) or not any(r.mode == selected_mode for r in validation_records):
            raise ValueError(f"Each mode needs training and validation conditions: {selected_mode}")
    manifest_provenance = None
    if manifest is not None:
        manifest_path = Path(manifest).resolve()
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_provenance = {
            "path": str(manifest_path),
            "sha256": file_hash(manifest_path),
            "coordinate_system": manifest_payload.get("coordinate_system"),
            "intensity_targets": manifest_payload.get("intensity_targets"),
        }
        quality_control_path = manifest_path.parent / "quality_control.json"
        if quality_control_path.exists():
            manifest_provenance["quality_control_path"] = str(quality_control_path.resolve())
            manifest_provenance["quality_control_sha256"] = file_hash(quality_control_path)
    input_contract = {
        "schema_version": 1, "metadata_names": list(METADATA_NAMES),
        "feature_set": config.feature_set, "phase_encoding": config.phase_encoding,
        "modes": sorted({r.mode for r in train_records}),
        "detuning_grids": {r.mode: r.detuning_hz.tolist() if r.detuning_hz is not None else None for r in train_records},
        "preprocessing_version": train_records[0].preprocessing_version,
        "voltage_convention": train_records[0].voltage_convention,
        "sweep_shape": [2, 512], "coefficient_shape": list(train_records[0].coefficients.shape),
        "coordinate_system": None if manifest_provenance is None else manifest_provenance["coordinate_system"],
    }
    audit = {"acquisitions": provenance(records), "input_contract": input_contract,
             "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
             "torch": str(torch.__version__), "config": asdict(config),
             "source_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}}
    if manifest_provenance is not None:
        audit["dataset_manifest"] = manifest_provenance
    # Do not leave output scaffolding behind when data validation fails.
    _check_output_directory(output_directory)
    prediction_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "provenance.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    stats.save(output_directory / "normalization.json")
    (output_directory / "split.json").write_text(
        json.dumps(split, indent=2), encoding="utf-8"
    )

    train_batch = _tensor_batch(train_records, stats, device)
    validation_batch = _tensor_batch(validation_records, stats, device)
    target_mean = torch.from_numpy(stats.target_mean).to(device)[None, :, None, None]
    target_std = torch.from_numpy(stats.target_std).to(device)[None, :, None, None]

    model = VirtualMicroscope(
        metadata_features=len(METADATA_NAMES),
        map_channels=2 * config.harmonics,
        latent_dim=config.latent_dim,
        projection_dim=config.projection_dim,
        feature_set=config.feature_set,
        phase_encoding=config.phase_encoding,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    start_time = time.perf_counter()

    def stage1_train_step():
        noisy_electrical = train_batch["electrical"] + config.electrical_noise_std * torch.randn_like(
            train_batch["electrical"]
        )
        return stage1_loss(
            model, noisy_electrical, train_batch["metadata"], train_batch["target"], train_batch["mask"]
        )

    def stage1_validation_step():
        return stage1_loss(
            model,
            validation_batch["electrical"],
            validation_batch["metadata"],
            validation_batch["target"],
            validation_batch["mask"],
        )

    stage1_history, stage1_retrieval = [], {}
    stage1_best_epoch, stage1_best_validation = None, None
    if use_stage1:
        stage1_optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.stage1_learning_rate, weight_decay=config.weight_decay
        )
        stage1_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            stage1_optimizer, mode="min", factor=0.5, patience=15, min_lr=1e-5
        )
        stage1_history, _, stage1_best_epoch, stage1_best_validation = _train_stage(
            name="stage1",
            model=model,
            optimizer=stage1_optimizer,
            scheduler=stage1_scheduler,
            epochs=config.stage1_epochs,
            patience=config.early_stopping_patience,
            minimum_epochs=config.minimum_epochs,
            train_step=stage1_train_step,
            validation_step=stage1_validation_step,
        )
        for split_name, selected_records in {
            "train": train_records,
            "validation": validation_records,
            "test": test_records,
        }.items():
            stage1_retrieval[split_name] = _retrieval_accuracy(model, selected_records, stats, device)

    for parameter in model.dhm_encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.dhm_projection.parameters():
        parameter.requires_grad_(False)
    if not use_cross_modal:
        model.electrical_projection.requires_grad_(False)
    stage2_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    stage2_optimizer = torch.optim.AdamW(
        stage2_parameters,
        lr=config.stage2_learning_rate,
        weight_decay=config.weight_decay,
    )
    stage2_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        stage2_optimizer, mode="min", factor=0.5, patience=18, min_lr=5e-6
    )

    def stage2_train_step():
        noisy_electrical = train_batch["electrical"] + config.electrical_noise_std * torch.randn_like(
            train_batch["electrical"]
        )
        return virtual_microscope_loss(
            model,
            noisy_electrical,
            train_batch["metadata"],
            train_batch["target"],
            train_batch["phase_positions"],
            target_mean,
            target_std,
            train_batch["mask"],
            use_latent_alignment=use_stage1,
            use_cross_modal=use_cross_modal,
        )

    def stage2_validation_step():
        return virtual_microscope_loss(
            model,
            validation_batch["electrical"],
            validation_batch["metadata"],
            validation_batch["target"],
            validation_batch["phase_positions"],
            target_mean,
            target_std,
            validation_batch["mask"],
            use_latent_alignment=use_stage1,
            use_cross_modal=use_cross_modal,
        )

    stage2_history, _, stage2_best_epoch, stage2_best_validation = _train_stage(
        name="stage2",
        model=model,
        optimizer=stage2_optimizer,
        scheduler=stage2_scheduler,
        epochs=config.stage2_epochs,
        patience=config.early_stopping_patience,
        minimum_epochs=config.minimum_epochs,
        train_step=stage2_train_step,
        validation_step=stage2_validation_step,
    )
    elapsed_seconds = time.perf_counter() - start_time

    model_config = {
        "metadata_features": len(METADATA_NAMES),
        "map_channels": 2 * config.harmonics,
        "latent_dim": config.latent_dim,
        "projection_dim": config.projection_dim,
        "feature_set": config.feature_set,
        "phase_encoding": config.phase_encoding,
    }
    checkpoint_path = output_directory / ("virtual_microscope_m1.pt" if mode == "M1" else "virtual_microscope.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_config,
            "training_config": asdict(config),
            "normalization": stats.to_json_dict(),
            "split": split,
            "input_contract": input_contract,
            "provenance": audit,
        },
        checkpoint_path,
    )

    reloaded = VirtualMicroscope(**model_config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reloaded.load_state_dict(checkpoint["model_state"], strict=True)

    per_condition: list[dict[str, object]] = []
    aggregate_metrics: dict[str, dict[str, float]] = {}
    final_retrieval: dict[str, float] = {}
    predictions_by_id: dict[str, np.ndarray] = {}
    split_records = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }
    for split_name, selected_records in split_records.items():
        predictions = _predict_coefficients(reloaded, selected_records, stats, device)
        predictions_by_id.update(
            {record.condition_id: prediction for record, prediction in zip(selected_records, predictions)}
        )
        aggregate_metrics[split_name] = aggregate_prediction_metrics(
            zip(predictions, selected_records)
        )
        if use_stage1:
            final_retrieval[split_name] = _retrieval_accuracy(reloaded, selected_records, stats, device)
        for record, prediction in zip(selected_records, predictions):
            values, arrays = condition_metrics(prediction, record)
            row: dict[str, object] = {
                "condition_id": record.condition_id,
                "mode": record.mode,
                "voltage_v": record.voltage_v,
                "split": split_name,
                **values,
            }
            per_condition.append(row)
            if split_name in {"validation", "test"}:
                _save_prediction(
                    prediction_directory / f"{record.condition_id}_prediction.npz",
                    record=record,
                    split_name=split_name,
                    prediction=prediction,
                    metrics=values,
                    arrays=arrays,
                )

    metrics: dict[str, object] = {
        "status": "phase_only_two_stage_feasibility" if use_stage1 else "phase_only_direct_feasibility",
        "device": str(device),
        "elapsed_seconds": elapsed_seconds,
        "condition_count": len(records),
        "parameter_count": parameter_count,
        "split": split,
        "config": asdict(config),
        "training": {
            "stage1_best_epoch": stage1_best_epoch,
            "stage1_best_validation_loss": stage1_best_validation,
            "stage2_best_epoch": stage2_best_epoch,
            "stage2_best_validation_loss": stage2_best_validation,
        },
        "stage1_cross_modal_retrieval_accuracy": stage1_retrieval,
        "final_cross_modal_retrieval_accuracy": final_retrieval,
        "aggregate_metrics": aggregate_metrics,
        "per_mode_metrics": {name: {m: aggregate_prediction_metrics((predictions_by_id[r.condition_id], r) for r in selected if r.mode == m) for m in sorted({r.mode for r in selected})} for name, selected in split_records.items()},
        "per_condition": sorted(
            per_condition, key=lambda row: float(row["voltage_v"])
        ),
        "metric_definitions": {
            "coefficient_rmse_rad": "RMSE pooled over retained C/S harmonic coefficient pixels",
            "coefficient_r2": "standard R2 pooled over retained C/S harmonic coefficient pixels",
            "measured_dynamic_circular_rmse_rad": "circular RMSE pooled over retained dynamic phase pixels and phase positions",
            "measured_dynamic_circular_r2": "R2 with circular residual SSE and wrapped measured-phase variance",
        },
        "assumptions": [
            "one complete acquisition condition is one independent sample",
            "phase-only H=3 targets at 100x100 resolution",
            "uniform phase positions because stroboscopic timestamps are unavailable",
            "frequency and acquisition pairing as recorded in provenance.json",
            "dynamic phase only; static DC phase is not predicted",
        ],
        "artifacts": {
            "checkpoint": str(checkpoint_path.resolve()),
            "predictions": str(prediction_directory.resolve()),
        },
    }
    if include_baselines:
        from .baselines import run_baselines
        metrics["baselines"] = run_baselines(records, split, output_directory / "baselines")
    (output_directory / "training_history.json").write_text(
        json.dumps(
            {"stage1": stage1_history, "stage2": stage2_history},
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    write_json(output_directory / "metrics.json", metrics)
    _write_report(output_directory, metrics)

    if create_plots:
        try:
            from .visualization import generate_all_comparisons

            metrics["artifacts"]["comparison_images"] = generate_all_comparisons(
                output_directory
            )
            write_json(output_directory / "metrics.json", metrics)
        except RuntimeError as error:
            print(f"Plot generation skipped: {error}", flush=True)

    print(f"Training complete. Results: {output_directory.resolve()}", flush=True)
    return metrics
