import unittest

import numpy as np

from pmut_dhm.baseline import RidgeHarmonicBaseline, acquisition_level_split


class BaselineTests(unittest.TestCase):
    def test_ridge_learns_multi_map_linear_relationship(self):
        features = np.arange(10, dtype=np.float64)[:, None]
        targets = np.stack((2.0 * features[:, 0], -features[:, 0]), axis=1)[:, :, None, None]
        model = RidgeHarmonicBaseline(alpha=1e-9).fit(features, targets)
        prediction = model.predict(np.asarray([4.5]))
        np.testing.assert_allclose(prediction[:, 0, 0], [9.0, -4.5], atol=1e-6)

    def test_split_never_duplicates_condition(self):
        conditions = [f"M1_{voltage}V" for voltage in range(1, 11)]
        split = acquisition_level_split(conditions, validation_fraction=0.2, test_fraction=0.2)
        flattened = split["train"] + split["validation"] + split["test"]
        self.assertEqual(set(flattened), set(conditions))
        self.assertEqual(len(flattened), len(set(flattened)))


if __name__ == "__main__":
    unittest.main()
