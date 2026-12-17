from __future__ import annotations

import unittest

import numpy as np
import torch

from virtual_microscope.losses import render_harmonics, virtual_microscope_loss
from virtual_microscope.metrics import circular_r2_score, circular_rmse, r2_score, rmse
from virtual_microscope.models import VirtualMicroscope


class MetricTests(unittest.TestCase):
    def test_perfect_prediction_has_zero_rmse_and_unit_r2(self):
        target = np.linspace(-1.0, 1.0, 100).reshape(10, 10)
        self.assertAlmostEqual(rmse(target, target), 0.0)
        self.assertAlmostEqual(r2_score(target, target), 1.0)
        self.assertAlmostEqual(circular_rmse(target, target), 0.0)
        self.assertAlmostEqual(circular_r2_score(target, target), 1.0)

    def test_circular_metric_handles_phase_wrap(self):
        target = np.asarray([-np.pi + 0.01, 0.5])
        prediction = np.asarray([np.pi - 0.01, 0.5])
        self.assertLess(circular_rmse(prediction, target), 0.02)


class ModelTests(unittest.TestCase):
    def test_stage2_shape_and_loss_are_finite(self):
        torch.manual_seed(3)
        model = VirtualMicroscope(
            metadata_features=11, map_channels=6, latent_dim=16, projection_dim=8
        )
        electrical = torch.randn(2, 2, 512)
        metadata = torch.randn(2, 11)
        target = torch.randn(2, 6, 100, 100)
        theta = torch.linspace(0.0, 2.0 * torch.pi, 8).repeat(2, 1)
        prediction = model(electrical, metadata)
        self.assertEqual(tuple(prediction.shape), (2, 6, 100, 100))
        total, components = virtual_microscope_loss(
            model,
            electrical,
            metadata,
            target,
            theta,
            torch.zeros(1, 6, 1, 1),
            torch.ones(1, 6, 1, 1),
        )
        self.assertTrue(torch.isfinite(total))
        self.assertIn("cross_modal", components)
        total.backward()
        self.assertIsNotNone(model.decoder.output.weight.grad)

    def test_harmonic_rendering(self):
        coefficients = torch.zeros(1, 2, 4, 4)
        coefficients[:, 0] = 2.0
        theta = torch.tensor([0.0, torch.pi / 2.0])
        rendered = render_harmonics(coefficients, theta)
        self.assertTrue(torch.allclose(rendered[:, 0], torch.full((1, 4, 4), 2.0)))
        self.assertTrue(torch.allclose(rendered[:, 1], torch.zeros(1, 4, 4), atol=1e-6))


if __name__ == "__main__":
    unittest.main()

