"""Verify a saved spatial benchmark without training or changing its artifacts."""

import csv
import json
from pathlib import Path

import numpy as np

from .data import load_acquisitions, records_for_ids
from .metrics import (
    aggregate_prediction_metrics, circular_difference, condition_metrics, measured_dynamic_cycle,
)
from .serialization import write_json
from .splits import validate_split


def _load_predictions(run_dir, model, records):
    pairs = []
    for record in records:
        filename = f"{record.condition_id}_prediction.npz"
        path = (run_dir / "predictions" / filename if model == "neural"
                else run_dir / "baselines" / f"{model}_{filename}")
        with np.load(path, allow_pickle=False) as artifact:
            if not np.array_equal(artifact["evaluation_mask"], record.mask):
                raise ValueError(f"Evaluation mask mismatch: {path}")
            prediction = artifact["predicted_coefficients"]
            if prediction.shape != record.coefficients.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid predicted coefficients: {path}")
            if model == "neural":
                targets = {
                    "target_coefficients": record.coefficients,
                    "phase_positions_rad": record.phase_positions,
                }
                for name, expected in targets.items():
                    if not np.array_equal(artifact[name], expected):
                        raise ValueError(f"{name} disagrees with the manifest target: {path}")
                expected_cycle = measured_dynamic_cycle(record)
                stored_cycle = artifact["measured_dynamic_cycle"]
                # Allow float32 roundoff from recomputing wrapped phase on a different platform.
                if stored_cycle.shape != expected_cycle.shape or not np.allclose(
                    circular_difference(stored_cycle, expected_cycle), 0.0, rtol=0, atol=1e-7
                ):
                    raise ValueError(f"Measured cycle disagrees with the manifest target: {path}")
        pairs.append((prediction, record))
    return pairs


def rescore_saved_run(run_directory, manifest, output_directory):
    run_dir, manifest, output_dir = map(Path, (run_directory, manifest, output_directory))
    if output_dir.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError("Write verification results outside the original run directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a fresh verification output directory")

    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    baseline_file = run_dir / "baselines" / "metrics.json"
    baselines = json.loads(baseline_file.read_text(encoding="utf-8")) if baseline_file.exists() else {}
    harmonics = saved["config"]["harmonics"]
    records = load_acquisitions(manifest.parent, manifest=manifest, mode="all", harmonics=harmonics)
    split = validate_split(records, saved["split"])
    pooled_rows, condition_rows = [], []
    for split_name in ("validation", "test"):
        selected = records_for_ids(records, split[split_name])
        for model, metrics in {"neural": saved, **baselines}.items():
            pairs = _load_predictions(run_dir, model, selected)
            scores = aggregate_prediction_metrics(pairs)
            for name, value in scores.items():
                original = metrics["aggregate_metrics"][split_name][name]
                if original is None and np.isnan(value):
                    continue
                if original is None or not np.isclose(value, original, rtol=1e-6, atol=1e-8):
                    raise ValueError(
                        f"{model}/{split_name}/{name}: recomputed {value}, saved {original}"
                    )
            pooled_rows.append({"model": model, "split": split_name, **scores})
            for prediction, record in pairs:
                values, _ = condition_metrics(prediction, record)
                condition_rows.append({
                    "model": model, "split": split_name, "condition_id": record.condition_id,
                    "mode": record.mode, "voltage_v": record.voltage_v, **values,
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("pooled_metrics.csv", pooled_rows), ("condition_metrics.csv", condition_rows)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(output_dir / "verification.json", {
        "run": str(run_dir.resolve()),
        "manifest": str(manifest.resolve()),
        "split": split,
        "checked": "Saved evaluation masks, neural targets, and pooled validation/test metrics",
        "pooled_metrics": pooled_rows,
    })
    for row in sorted(pooled_rows, key=lambda row: (row["split"], row["measured_dynamic_circular_rmse_rad"])):
        print(f"{row['split']:10s} {row['model']:22s} {row['measured_dynamic_circular_rmse_rad']:.4f} rad")
    print(f"Verified held-out metrics saved to {output_dir.resolve()}")
