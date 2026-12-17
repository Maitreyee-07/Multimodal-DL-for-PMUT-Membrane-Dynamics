"""Side-by-side ground-truth/prediction visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "Matplotlib is required for comparison images. Install requirements.txt."
        ) from error
    return plt


def save_condition_comparison(prediction_path: str | Path, output_path: str | Path) -> None:
    plt = _require_matplotlib()
    prediction_path = Path(prediction_path)
    with np.load(prediction_path, allow_pickle=False) as data:
        condition_id = str(data["condition_id"])
        split = str(data["split"])
        index = int(data["selected_phase_index"])
        angle = float(data["phase_positions_rad"][index])
        measured = data["measured_dynamic_cycle"][index]
        predicted = data["predicted_dynamic_cycle"][index]
        rmse_value = float(data["selected_map_circular_rmse_rad"])
        r2_value = float(data["selected_map_circular_r2"])
        mask = data["evaluation_mask"].astype(bool) if "evaluation_mask" in data else np.ones(measured.shape, dtype=bool)
    measured = np.angle(np.exp(1j * measured))
    predicted = np.angle(np.exp(1j * predicted))
    error = np.angle(np.exp(1j * (predicted - measured)))
    measured = np.where(mask, measured, np.nan)
    predicted = np.where(mask, predicted, np.nan)
    error = np.where(mask, error, np.nan)

    limit = float(
        max(
            np.nanpercentile(np.abs(measured), 99),
            np.nanpercentile(np.abs(predicted), 99),
            1e-3,
        )
    )
    limit = min(limit, float(np.pi))
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    original_image = axes[0].imshow(measured, cmap="twilight", vmin=-limit, vmax=limit)
    axes[0].set_title("Original DHM dynamic phase")
    axes[1].imshow(predicted, cmap="twilight", vmin=-limit, vmax=limit)
    axes[1].set_title("Predicted dynamic phase")
    error_limit = max(float(np.nanpercentile(np.abs(error), 99)), 1e-3)
    error_image = axes[2].imshow(error, cmap="coolwarm", vmin=-error_limit, vmax=error_limit)
    axes[2].set_title("Circular error")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.colorbar(original_image, ax=axes[:2], shrink=0.82, label="Phase change (rad)")
    figure.colorbar(error_image, ax=axes[2], shrink=0.82, label="Error (rad)")
    figure.suptitle(
        f"{condition_id} ({split}), phase angle {np.degrees(angle):.1f}° | "
        f"RMSE={rmse_value:.4f} rad, R²={r2_value:.4f}",
        fontsize=12,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_held_out_grid(run_directory: str | Path) -> Path:
    plt = _require_matplotlib()
    run_directory = Path(run_directory)
    metrics = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))
    rows = [
        row
        for row in metrics["per_condition"]
        if row["split"] in {"validation", "test"}
    ]
    rows.sort(key=lambda row: (row["split"], float(row["voltage_v"])))
    figure, axes = plt.subplots(
        len(rows), 3, figsize=(11.5, 3.15 * len(rows)), constrained_layout=True, squeeze=False
    )
    for row_index, row in enumerate(rows):
        prediction_path = run_directory / "predictions" / f"{row['condition_id']}_prediction.npz"
        with np.load(prediction_path, allow_pickle=False) as data:
            index = int(data["selected_phase_index"])
            measured = np.angle(np.exp(1j * data["measured_dynamic_cycle"][index]))
            predicted = np.angle(np.exp(1j * data["predicted_dynamic_cycle"][index]))
            mask = data["evaluation_mask"].astype(bool) if "evaluation_mask" in data else np.ones(measured.shape, dtype=bool)
        measured = np.where(mask, measured, np.nan)
        predicted = np.where(mask, predicted, np.nan)
        error = np.angle(np.exp(1j * (predicted - measured)))
        limit = min(
            max(
                float(np.nanpercentile(np.abs(measured), 99)),
                float(np.nanpercentile(np.abs(predicted), 99)),
                1e-3,
            ),
            float(np.pi),
        )
        error_limit = max(float(np.nanpercentile(np.abs(error), 99)), 1e-3)
        axes[row_index, 0].imshow(measured, cmap="twilight", vmin=-limit, vmax=limit)
        axes[row_index, 1].imshow(predicted, cmap="twilight", vmin=-limit, vmax=limit)
        axes[row_index, 2].imshow(error, cmap="coolwarm", vmin=-error_limit, vmax=error_limit)
        selected_r2 = row["selected_map_circular_r2"]
        r2_label = "unavailable" if selected_r2 is None else f"{selected_r2:.3f}"
        axes[row_index, 0].set_ylabel(
            f"{row['condition_id']} ({row['split']})\n"
            f"RMSE {row['selected_map_circular_rmse_rad']:.3f} rad\n"
            f"R² {r2_label}"
        )
        for column in range(3):
            axes[row_index, column].set_xticks([])
            axes[row_index, column].set_yticks([])
    axes[0, 0].set_title("Original DHM phase")
    axes[0, 1].set_title("Predicted phase")
    axes[0, 2].set_title("Circular error")
    output_path = run_directory / "held_out_phase_comparisons.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def generate_all_comparisons(run_directory: str | Path) -> list[str]:
    run_directory = Path(run_directory)
    comparison_directory = run_directory / "comparisons"
    outputs: list[str] = []
    for prediction_path in sorted((run_directory / "predictions").glob("*_prediction.npz")):
        output_path = comparison_directory / prediction_path.name.replace(
            "_prediction.npz", "_phase_comparison.png"
        )
        save_condition_comparison(prediction_path, output_path)
        outputs.append(str(output_path.resolve()))
    outputs.append(str(save_held_out_grid(run_directory).resolve()))
    return outputs
