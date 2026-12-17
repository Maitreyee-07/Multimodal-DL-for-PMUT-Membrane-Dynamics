from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from virtual_microscope.data import load_acquisitions, fit_normalization, METADATA_NAMES
from virtual_microscope.manifest import load_electrical, validate_records
from virtual_microscope.splits import validate_split, make_folds
from virtual_microscope.models import VirtualMicroscope
from virtual_microscope.losses import stage1_loss, virtual_microscope_loss, map_gradient_loss
from virtual_microscope.metrics import condition_metrics, aggregate_prediction_metrics, render_harmonics
from virtual_microscope.baselines import HarmonicBaseline, run_baselines
from virtual_microscope.training import TrainingConfig, train_virtual_microscope
from virtual_microscope.inference import predict_electrical
from virtual_microscope.benchmark import cross_validate


def fixture(root, count=5):
    entries = []
    y, x = np.mgrid[:100, :100]
    shape = np.sin(np.pi * x / 100) * np.sin(np.pi * y / 100)
    theta = np.linspace(0, 2 * np.pi, 8, endpoint=False).astype(np.float32)
    for number in range(1, count + 1):
        identifier = f"acq_{number}"
        coefficients = np.stack((shape, shape * 0.2)).astype(np.float32) * number * 0.05
        electrical = root / f"{identifier}_electrical.npz"
        phase = root / f"{identifier}_phase.npz"
        grid = np.linspace(-1000, 1000, 512)
        np.savez_compressed(electrical, sweep_xy=np.ones((3, 2, 512), dtype=np.float32) * number,
            voltage_v=float(number), drive_frequency_hz=482510., detuning_hz=grid,
            summary_names=np.asarray(METADATA_NAMES[2:]),
            summary_features=np.asarray([number, number * 0.2, number * 1.1, 0.2, 482510., number * 1.2, 50., 0.001, 1.]))
        np.savez_compressed(phase, coefficients=coefficients, dc=np.zeros((100, 100), dtype=np.float32),
            cycle=render_harmonics(coefficients, theta), phase_positions_rad=theta,
            voltage_v=float(number), drive_frequency_hz=482510.)
        entries.append({"condition_id": identifier, "group_id": identifier, "mode": "M1",
            "device_id": "device1", "session_id": "session1", "repetition_id": "1",
            "voltage_v": number, "drive_frequency_hz": 482510., "voltage_convention": "Vpp",
            "preprocessing_version": "synthetic-v1", "electrical_path": electrical.name, "phase_path": phase.name})
    path = root / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "acquisitions": entries}), encoding="utf-8")
    return path


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = fixture(self.root)
        self.records = load_acquisitions(self.root, manifest=self.manifest, harmonics=1)
        self.split = {"train": ["acq_2", "acq_3"], "validation": ["acq_1"], "test": ["acq_4", "acq_5"]}

    def test_manifest_metadata_duplicate_and_grid_validation(self):
        payload = json.loads(self.manifest.read_text())
        payload["acquisitions"][0]["drive_frequency_hz"] = 1000
        self.manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_acquisitions(self.root, manifest=self.manifest, harmonics=1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_records(self.records + [self.records[0]])
        with self.assertRaisesRegex(ValueError, "grids"):
            validate_records([replace(self.records[0], detuning_hz=self.records[0].detuning_hz + 10), *self.records[1:]])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            validate_records([replace(self.records[0], metadata=np.full(11, np.nan)), *self.records[1:]])

    def test_manifest_mode_selection_and_fixed_masks(self):
        payload = json.loads(self.manifest.read_text())
        for entry in payload["acquisitions"]:
            entry["mode"] = "M2"
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:90, 10:90] = True
        np.save(self.root / "membrane.npy", mask)
        for entry in payload["acquisitions"]:
            entry["physical_mask"] = {"path": "membrane.npy", "provenance": "synthetic fixed square", "scope": "fixed_reference"}
        self.manifest.write_text(json.dumps(payload))
        records = load_acquisitions(self.root, manifest=self.manifest, mode="M2", harmonics=1)
        self.assertTrue(all(r.mode == "M2" and r.mask.sum() == 6400 for r in records))
        self.assertEqual(len(load_acquisitions(self.root, manifest=self.manifest, mode="all", harmonics=1)), 5)
        with self.assertRaisesRegex(ValueError, "No acquisitions"):
            load_acquisitions(self.root, manifest=self.manifest, mode="M1", harmonics=1)
        with self.assertRaisesRegex(ValueError, "fixed within"):
            validate_records([replace(records[0], physical_mask=np.ones((100, 100), dtype=bool)), *records[1:]])

    def test_legacy_checkpoint_and_strict_json(self):
        from virtual_microscope.serialization import write_json
        stats = fit_normalization(self.records[:3])
        model_config = {"metadata_features": 11, "map_channels": 2, "latent_dim": 8, "projection_dim": 4}
        model = VirtualMicroscope(**model_config).eval()
        checkpoint = self.root / "legacy.pt"
        torch.save({"model_state": model.state_dict(), "model_config": model_config,
                    "normalization": stats.to_json_dict()}, checkpoint)
        output = predict_electrical(checkpoint, self.records[0].electrical_path, self.root / "legacy_prediction.npz")
        self.assertTrue(output.exists())
        self.assertTrue(json.loads(output.with_suffix(".json").read_text())["legacy_contract_unavailable"])
        write_json(self.root / "undefined.json", {"r2": float("nan"), "sd": None})
        self.assertEqual(json.loads((self.root / "undefined.json").read_text()), {"r2": None, "sd": None})

    def test_group_leakage_and_calibration_rejected(self):
        validate_split(self.records, self.split)
        repeated = [replace(r, group_id="shared") if r.condition_id in ("acq_2", "acq_4") else r for r in self.records]
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_split(repeated, self.split)
        repeated = [replace(r, voltage_v=2., metadata=self.records[1].metadata) if r.condition_id == "acq_4" else r for r in self.records]
        with self.assertRaisesRegex(ValueError, "crosses"):
            validate_split(repeated, self.split)
        info = json.dumps([json.dumps({"physical_mask": {"scope": "training_calibration", "calibration_ids": ["acq_4"]}})])
        with self.assertRaisesRegex(ValueError, "calibration"):
            validate_split([replace(r, mask_provenance=info) for r in self.records], self.split)

    def test_folds_keep_voltages_and_frequency_blocks_together(self):
        folds = make_folds(self.records)
        self.assertEqual(len(folds), 5)
        self.assertEqual(sorted(i for f in folds for i in f["split"]["test"]), sorted(r.condition_id for r in self.records))
        frequency_records = []
        for index, r in enumerate(self.records):
            meta = r.metadata.copy()
            meta[1] += index * 100
            frequency_records.append(replace(r, metadata=meta))
        for fold in make_folds(frequency_records, strategy="frequency", blocks=3):
            validate_split(frequency_records, fold["split"])
        with self.assertRaisesRegex(ValueError, "three distinct"):
            make_folds(self.records, strategy="frequency")

    def test_normalization_and_templates_ignore_masked_and_test_targets(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        selected = [replace(r, physical_mask=mask) for r in self.records[:3]]
        damaged = [replace(r, coefficients=np.where(mask[None], r.coefficients, 1e6)) for r in selected]
        first, second = fit_normalization(selected), fit_normalization(damaged)
        np.testing.assert_array_equal(first.target_mean, second.target_mean)
        model = HarmonicBaseline("voltage_template").fit(selected)
        prediction = model.predict(self.records[3:])
        np.testing.assert_allclose(prediction[:, :, mask], np.stack([r.coefficients[:, mask] for r in self.records[3:]]), atol=1e-6)
        result = run_baselines(self.records, self.split, self.root / "baseline1")
        altered = [replace(r, coefficients=r.coefficients * 10, measured_cycle=r.measured_cycle * 10) if r.condition_id in self.split["test"] else r for r in self.records]
        again = run_baselines(altered, self.split, self.root / "baseline2")
        for kind in result:
            self.assertEqual(result[kind]["selected_alpha"], again[kind]["selected_alpha"])
            with np.load(self.root / "baseline1" / f"{kind}_M1.npz") as a, np.load(self.root / "baseline2" / f"{kind}_M1.npz") as b:
                np.testing.assert_array_equal(a["weights"], b["weights"])

    def test_masked_metrics_ignore_exterior(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        record = replace(self.records[0], physical_mask=mask)
        prediction = record.coefficients.copy()
        prediction[:, ~mask] += 100
        values, _ = condition_metrics(prediction, record)
        self.assertAlmostEqual(values["coefficient_rmse_rad"], 0)
        self.assertLess(aggregate_prediction_metrics([(prediction, record)])["measured_dynamic_circular_rmse_rad"], 1e-6)

    def test_feature_ablations_are_invariant_to_excluded_inputs(self):
        torch.set_num_threads(2)
        x = torch.randn(2, 2, 512)
        metadata = torch.randn(2, 11)
        for feature in ("xy", "summaries", "voltage_frequency", "electrical"):
            model = VirtualMicroscope(metadata_features=11, map_channels=2, latent_dim=8,
                                      feature_set=feature, phase_encoding="sincos").eval()
            x2, m2 = x.clone(), metadata.clone()
            if feature in ("summaries", "voltage_frequency"):
                x2 += 100
            if feature == "xy":
                m2 += 100
            if feature == "voltage_frequency":
                m2[:, 2:] += 100
            if feature == "electrical":
                m2[:, :2] += 100
            with torch.no_grad():
                torch.testing.assert_close(model(x, metadata), model(x2, m2), rtol=0, atol=0)
        model = VirtualMicroscope(metadata_features=11, map_channels=2, latent_dim=8, phase_encoding="sincos").eval()
        m2 = metadata.clone()
        m2[:, 5] += 2 * np.pi
        with torch.no_grad():
            torch.testing.assert_close(model(x, metadata), model(x, m2), rtol=1e-4, atol=1e-5)

    def test_masked_losses_ignore_exterior_targets_and_boundary_gradients(self):
        model = VirtualMicroscope(metadata_features=11, map_channels=2, latent_dim=8).eval()
        x, meta = torch.randn(1, 2, 512), torch.randn(1, 11)
        mask = torch.zeros(1, 100, 100, dtype=torch.bool)
        mask[:, 20:80, 20:80] = True
        target = torch.randn(1, 2, 100, 100)
        damaged = torch.where(mask[:, None], target, torch.full_like(target, 1e6))
        a, _ = stage1_loss(model, x, meta, target, mask)
        b, _ = stage1_loss(model, x, meta, damaged, mask)
        torch.testing.assert_close(a, b)
        args = (torch.linspace(0, 6, 8), torch.zeros(1, 2, 1, 1), torch.ones(1, 2, 1, 1))
        a, _ = virtual_microscope_loss(model, x, meta, target, *args, mask)
        b, _ = virtual_microscope_loss(model, x, meta, damaged, *args, mask)
        torch.testing.assert_close(a, b)
        self.assertEqual(float(map_gradient_loss(target, damaged, mask)), 0.)

    def test_training_checkpoint_and_electrical_only_inference(self):
        config = TrainingConfig(harmonics=1, latent_dim=8, projection_dim=4, stage1_epochs=1, stage2_epochs=1,
                                phase_encoding="sincos", feature_set="xy")
        (self.root / "run/predictions").mkdir(parents=True)
        result = train_virtual_microscope(self.root, self.root / "run", manifest=self.manifest,
            config=config, split_override=self.split, create_plots=False, device_name="cpu")
        checkpoint = result["artifacts"]["checkpoint"]
        # Move all DHM targets away. Inference can only access the electrical NPZ.
        for r in self.records:
            Path(r.phase_path).rename(Path(r.phase_path).with_suffix(".unavailable"))
        electrical = self.records[3].electrical_path
        output = predict_electrical(checkpoint, electrical, self.root / "prediction.npz",
            phase_positions=self.records[3].phase_positions, preprocessing_version="synthetic-v1", voltage_convention="Vpp")
        with np.load(output) as predicted, np.load(self.root / "run/predictions/acq_4_prediction.npz") as evaluated:
            np.testing.assert_allclose(predicted["predicted_coefficients"], evaluated["predicted_coefficients"], atol=1e-5)
        with self.assertRaisesRegex(ValueError, "not trained"):
            predict_electrical(checkpoint, electrical, self.root / "bad.npz", mode="M2")
        with self.assertRaisesRegex(ValueError, "preprocessing_version"):
            predict_electrical(checkpoint, electrical, self.root / "bad.npz")
        payload = dict(np.load(electrical))
        payload["detuning_hz"] = payload["detuning_hz"] + 10
        np.savez_compressed(self.root / "bad_grid.npz", **payload)
        with self.assertRaisesRegex(ValueError, "grid"):
            predict_electrical(checkpoint, self.root / "bad_grid.npz", self.root / "bad.npz")

    def test_cross_validation_end_to_end(self):
        # Three outer folds and two seeds exercise artifact isolation and aggregation.
        root = self.root / "cvdata"
        root.mkdir()
        manifest = fixture(root, 3)
        result = cross_validate(root, self.root / "cv", manifest=manifest, seeds=[3, 7], feature_sets=["voltage_frequency"],
            config=TrainingConfig(harmonics=1, latent_dim=8, projection_dim=4, stage1_epochs=1, stage2_epochs=1), device="cpu")
        self.assertEqual(result["fold_count"], 3)
        neural = next(r for r in result["summary"] if r["model"] == "neural_voltage_frequency")
        self.assertEqual(len(neural["per_seed_macro_metrics"]), 2)
        self.assertTrue((self.root / "cv/held_out_metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
