import unittest

from pmut_dhm.models import TORCH_AVAILABLE, ElectricalToDHM

if TORCH_AVAILABLE:
    import torch


class OptionalModelTests(unittest.TestCase):
    def test_missing_torch_has_actionable_error(self):
        if TORCH_AVAILABLE:
            self.skipTest("PyTorch is installed in this environment")
        with self.assertRaisesRegex(RuntimeError, "requirements-model"):
            ElectricalToDHM(map_channels=6, electrical_channels=2, metadata_features=8)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
    def test_small_config_runs_autoencoder_and_diffusion_loss(self):
        model = ElectricalToDHM(
            map_channels=6,
            electrical_channels=2,
            metadata_features=3,
            latent_channels=2,
            condition_dim=16,
            autoencoder_base=8,
            denoiser_base=8,
            transformer_layers=1,
            attention_heads=4,
            diffusion_timesteps=20,
        )
        target = torch.randn(1, 6, 16, 16)
        electrical = torch.randn(1, 2, 32)
        metadata = torch.randn(1, 3)
        self.assertEqual(tuple(model.autoencoder(target).shape), tuple(target.shape))
        loss = model.diffusion_loss(target, electrical, metadata)
        self.assertTrue(bool(torch.isfinite(loss)))


if __name__ == "__main__":
    unittest.main()
