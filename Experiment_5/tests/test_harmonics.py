import unittest

import numpy as np

from pmut_dhm.harmonics import (
    circular_mean,
    fit_harmonics,
    infer_sequence_layout,
    render_harmonics,
    uniform_phase_positions,
)


class HarmonicTests(unittest.TestCase):
    def test_detects_three_repetitions_plus_endpoint(self):
        layout = infer_sequence_layout(193, 64, 3)
        self.assertEqual(layout.stored_repetitions, 3)
        self.assertTrue(layout.has_duplicate_endpoint)
        self.assertEqual(layout.used_frames, 192)

    def test_circular_mean_crosses_wrap_boundary(self):
        values = np.asarray([np.pi - 0.1, -np.pi + 0.1])
        mean = float(circular_mean(values))
        self.assertAlmostEqual(abs(mean), np.pi, places=5)

    def test_recovers_known_harmonics_and_renders_cycle(self):
        theta = uniform_phase_positions(16)
        dc = np.asarray([[0.2, -0.4], [0.1, 0.0]], dtype=np.float32)
        c1 = np.asarray([[1.0, 0.2], [-0.3, 0.8]], dtype=np.float32)
        s1 = np.asarray([[0.5, -0.7], [0.4, 0.1]], dtype=np.float32)
        c2 = np.asarray([[0.1, 0.3], [0.0, -0.2]], dtype=np.float32)
        s2 = np.asarray([[-0.2, 0.0], [0.1, 0.2]], dtype=np.float32)
        sequence = (
            dc[None]
            + np.cos(theta)[:, None, None] * c1
            + np.sin(theta)[:, None, None] * s1
            + np.cos(2 * theta)[:, None, None] * c2
            + np.sin(2 * theta)[:, None, None] * s2
        )
        fit = fit_harmonics(sequence, theta, harmonics=2)
        np.testing.assert_allclose(fit.dc, dc, atol=1e-6)
        np.testing.assert_allclose(fit.coefficients, np.stack((c1, s1, c2, s2)), atol=1e-6)
        np.testing.assert_allclose(render_harmonics(fit, theta), sequence, atol=1e-6)
        self.assertLess(fit.residual_rmse, 1e-6)


if __name__ == "__main__":
    unittest.main()
