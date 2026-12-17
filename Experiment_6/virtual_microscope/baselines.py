"""Training-only harmonic templates and scalar ridge baselines."""
from pathlib import Path
import json
import numpy as np
from .metrics import aggregate_prediction_metrics, condition_metrics
from .serialization import write_json


class HarmonicBaseline:
    def __init__(self, kind, alpha=1.0):
        if kind not in ("voltage_template", "electrical_template", "voltage_frequency", "summaries"):
            raise ValueError("Unknown baseline")
        self.kind, self.alpha = kind, alpha

    def features(self, records):
        if self.kind.endswith("template"):
            index = 0 if self.kind == "voltage_template" else 4
            return np.asarray([[r.metadata[index]] for r in records], dtype=np.float64)
        indices = [0, 1] if self.kind == "voltage_frequency" else list(range(11))
        values = np.asarray([r.metadata[indices] for r in records], dtype=np.float64)
        return np.column_stack((np.ones(len(records)), (values - self.mean) / self.std))

    def fit(self, records):
        self.shape = records[0].coefficients.shape
        indices = [0, 1] if self.kind == "voltage_frequency" else list(range(11))
        values = np.asarray([r.metadata[indices] for r in records], dtype=np.float64)
        self.mean, self.std = values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6)
        x = self.features(records)
        targets = np.stack([np.where(r.mask[None], r.coefficients, 0).reshape(-1) for r in records]).astype(np.float64)
        masks = np.stack([np.broadcast_to(r.mask, r.coefficients.shape).reshape(-1) for r in records])
        self.weights = np.zeros((x.shape[1], targets.shape[1]))
        # Share solves across pixels having the same valid-training-acquisition pattern.
        patterns, inverse = np.unique(masks.T, axis=0, return_inverse=True)
        penalty = np.eye(x.shape[1]) * self.alpha
        if self.kind.endswith("template"):
            penalty[:] = 0
        else:
            penalty[0, 0] = 0
        for number, valid in enumerate(patterns):
            if not valid.any():
                continue  # No training support: output zero, retain these pixels in evaluation.
            columns = inverse == number
            design = x[valid]
            rhs = targets[valid][:, columns]
            self.weights[:, columns] = np.linalg.pinv(design.T @ design + penalty) @ design.T @ rhs
        self.support = masks.any(axis=0).reshape(self.shape)
        return self

    def predict(self, records):
        return (self.features(records) @ self.weights).reshape(len(records), *self.shape).astype(np.float32)

    def save(self, path):
        np.savez_compressed(path, kind=self.kind, alpha=self.alpha, weights=self.weights,
                            mean=self.mean, std=self.std, shape=self.shape, training_support=self.support)


def run_baselines(records, split, output_directory):
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for kind in ("voltage_template", "electrical_template", "voltage_frequency", "summaries"):
        predicted = {}
        selected_alpha = {}
        support = {}
        for mode in sorted({r.mode for r in records}):
            train = [r for r in records if r.mode == mode and r.condition_id in split["train"]]
            validation = [r for r in records if r.mode == mode and r.condition_id in split["validation"]]
            selected = [r for r in records if r.mode == mode]
            if not train or not validation:
                raise ValueError(f"Baseline comparison requires training and validation acquisitions for {mode}")
            candidates = [0.0] if kind.endswith("template") else [0.01, 0.1, 1.0, 10.0, 100.0]
            best, best_score = None, float("inf")
            for alpha in candidates:
                candidate = HarmonicBaseline(kind, alpha).fit(train)
                score = aggregate_prediction_metrics(zip(candidate.predict(validation), validation))["measured_dynamic_circular_rmse_rad"]
                if score < best_score:
                    best, best_score = candidate, score
            if best is None:
                raise ValueError("No finite baseline validation score")
            selected_alpha[mode] = best.alpha
            predicted.update({r.condition_id: p for r, p in zip(selected, best.predict(selected))})
            support[mode] = int(best.support[0].sum())
            best.save(root / f"{kind}_{mode}.npz")
        per_condition = []
        aggregate = {}
        by_mode = {}
        for split_name, ids in split.items():
            selected = [r for r in records if r.condition_id in ids]
            aggregate[split_name] = aggregate_prediction_metrics((predicted[r.condition_id], r) for r in selected)
            by_mode[split_name] = {m: aggregate_prediction_metrics((predicted[r.condition_id], r) for r in selected if r.mode == m) for m in sorted({r.mode for r in selected})}
            for r in selected:
                values, _ = condition_metrics(predicted[r.condition_id], r)
                per_condition.append({"condition_id": r.condition_id, "mode": r.mode, "split": split_name, **values})
                if split_name != "train":
                    np.savez_compressed(root / f"{kind}_{r.condition_id}_prediction.npz", predicted_coefficients=predicted[r.condition_id], evaluation_mask=r.mask)
        results[kind] = {"selected_alpha": selected_alpha, "training_supported_pixels": support,
                         "aggregate_metrics": aggregate, "per_mode_metrics": by_mode, "per_condition": per_condition}
    write_json(root / "metrics.json", results)
    return results
