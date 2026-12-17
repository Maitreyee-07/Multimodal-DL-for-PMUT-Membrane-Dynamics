from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from virtual_microscope.data import default_m1_split, fit_normalization, load_acquisitions


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = Path(__file__).resolve().parents[2] / "Experiment_5" / "Output" / "idea_pipeline"
        if not list(cls.artifacts.glob("M1_*V_phase_h3_stride8.npz")):
            raise unittest.SkipTest("Real M1 processed artifacts are not included in this checkout; synthetic contract tests run separately")

    def test_loads_ten_complete_m1_acquisitions(self):
        records = load_acquisitions(self.artifacts)
        self.assertEqual(len(records), 10)
        self.assertEqual(records[0].condition_id, "M1_1V")
        self.assertEqual(records[-1].condition_id, "M1_10V")
        self.assertEqual(records[0].electrical.shape, (2, 512))
        self.assertEqual(records[0].coefficients.shape, (6, 100, 100))

    def test_split_is_disjoint_and_normalization_is_training_only(self):
        records = load_acquisitions(self.artifacts)
        split = default_m1_split(records)
        sets = [set(split[name]) for name in ("train", "validation", "test")]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        training = [record for record in records if record.condition_id in sets[0]]
        stats = fit_normalization(training)
        normalized = np.stack(
            [stats.normalize_target(record.coefficients) for record in training]
        )
        np.testing.assert_allclose(normalized.mean(axis=(0, 2, 3)), 0.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
