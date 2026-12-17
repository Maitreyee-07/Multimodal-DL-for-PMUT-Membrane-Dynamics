"""Outer condition CV with inner validation and identical folds for all inputs."""
from dataclasses import replace
from pathlib import Path
import csv
import json
import numpy as np
from .data import load_acquisitions
from .splits import make_folds
from .baselines import run_baselines
from .training import TrainingConfig, train_virtual_microscope
from .manifest import provenance
from .models import FEATURE_SETS
from .serialization import write_json


def cross_validate(data_directory, output_directory, *, manifest=None, mode="M1",
                   strategy="voltage", blocks=3, seeds=(17, 29, 43),
                   feature_sets=("voltage_frequency", "xy", "summaries", "full"),
                   config=None, device="auto"):
    config = config or TrainingConfig()
    if not seeds or len(set(seeds)) != len(seeds) or not feature_sets or len(set(feature_sets)) != len(feature_sets):
        raise ValueError("Specify nonempty unique seeds and feature sets")
    if set(feature_sets) - set(FEATURE_SETS):
        raise ValueError("Unknown feature set")
    records = load_acquisitions(data_directory, manifest=manifest, mode=mode, harmonics=config.harmonics, stride=config.stride)
    folds = make_folds(records, strategy=strategy, blocks=blocks)
    root = Path(output_directory)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a fresh benchmark output directory")
    root.mkdir(parents=True, exist_ok=True)
    (root / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    (root / "provenance.json").write_text(json.dumps(provenance(records), indent=2), encoding="utf-8")
    rows = []
    keys = ("coefficient_rmse_rad", "coefficient_r2", "measured_dynamic_circular_rmse_rad", "measured_dynamic_circular_r2")

    def collect(result, model, seed, fold):
        for row in result["per_condition"]:
            if row["split"] == "test":
                rows.append({"fold": fold["fold"], "regime": fold["regime"], "model": model,
                    "seed": seed, "condition_id": row["condition_id"], "mode": row["mode"],
                    **{key: row[key] for key in keys}})
        with (root / "held_out_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    for fold in folds:
        fold_dir = root / f"fold_{fold['fold']:03d}"
        baselines = run_baselines(records, fold["split"], fold_dir / "baselines")
        for name, result in baselines.items():
            collect(result, "baseline_" + name, "deterministic", fold)
        for feature_set in feature_sets:
            for seed in seeds:
                result = train_virtual_microscope(data_directory, fold_dir / f"{feature_set}_seed_{seed}",
                    config=replace(config, seed=seed, feature_set=feature_set), device_name=device,
                    manifest=manifest, mode=mode, split_override=fold["split"], create_plots=False, include_baselines=False)
                label = "neural" if config.training_variant == "two_stage" else config.training_variant
                collect(result, f"{label}_{feature_set}", seed, fold)
    summaries = []
    for model, selected_mode in sorted({(r["model"], r["mode"]) for r in rows}):
        selected = [r for r in rows if r["model"] == model and r["mode"] == selected_mode]
        seed_scores = []
        for seed in sorted({str(r["seed"]) for r in selected}):
            seed_rows = [r for r in selected if str(r["seed"]) == seed]
            # Average repeated acquisitions within each operating condition, then conditions.
            by_id = {r.condition_id: r for r in records}
            operating = {(by_id[r["condition_id"]].voltage_v, float(by_id[r["condition_id"]].metadata[1])) for r in seed_rows}
            values = {}
            for key in keys:
                scores = [np.mean([r[key] for r in seed_rows if (by_id[r["condition_id"]].voltage_v, float(by_id[r["condition_id"]].metadata[1])) == condition]) for condition in operating]
                values[key] = float(np.mean(scores))
            seed_scores.append({"seed": seed, **values})
        summaries.append({"model": model, "mode": selected_mode, "per_seed_macro_metrics": seed_scores,
            "mean": {key: float(np.mean([s[key] for s in seed_scores])) for key in keys},
            "std_across_seeds": {key: float(np.std([s[key] for s in seed_scores], ddof=1)) if len(seed_scores) > 1 else None for key in keys}})
    result = {"strategy": strategy, "seeds": list(seeds), "feature_sets": list(feature_sets),
        "training_variant": config.training_variant,
        "fold_count": len(folds), "summary": summaries,
        "averaging": "Acquisition metrics averaged within mode/voltage/frequency, then equally across conditions per seed. Seed SD is optimization variability, not measurement uncertainty.",
        "validation": "Outer test level/block held out; next level/block is fixed inner validation. Normalization/templates fit on train only; early stopping and ridge alpha selected on validation only."}
    write_json(root / "summary.json", result)
    return result
