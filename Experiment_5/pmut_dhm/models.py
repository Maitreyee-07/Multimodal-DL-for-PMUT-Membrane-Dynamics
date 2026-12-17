"""PyTorch implementation of the conditional latent-diffusion architecture.

PyTorch is an optional heavy dependency.  The data audit and harmonic pipeline
remain usable without it; model constructors raise a clear error when it is not
installed.
"""

from __future__ import annotations

import math

try:
    import torch
    from torch import nn
    import torch.nn.functional as functional

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on lightweight installations
    torch = None
    nn = None
    functional = None
    TORCH_AVAILABLE = False


def require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for neural training. Install requirements-model.txt "
            "in a fresh environment; the checked-in legacy virtual environments are not portable."
        )


if TORCH_AVAILABLE:

    def _groups(channels: int) -> int:
        for candidate in (8, 4, 2, 1):
            if channels % candidate == 0:
                return candidate
        return 1


    class ElectricalEncoder(nn.Module):
        """1D CNN plus Transformer over demodulator quadratures/time traces."""

        def __init__(
            self,
            input_channels: int = 2,
            embedding_dim: int = 128,
            transformer_layers: int = 2,
            heads: int = 4,
        ) -> None:
            super().__init__()
            self.convolution = nn.Sequential(
                nn.Conv1d(input_channels, 64, kernel_size=9, stride=2, padding=4),
                nn.GELU(),
                nn.Conv1d(64, embedding_dim, kernel_size=7, stride=2, padding=3),
                nn.GELU(),
                nn.Conv1d(embedding_dim, embedding_dim, kernel_size=5, stride=2, padding=2),
            )
            layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=heads,
                dim_feedforward=embedding_dim * 4,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
            self.normalization = nn.LayerNorm(embedding_dim)

        def forward(self, waveform):
            tokens = self.convolution(waveform).transpose(1, 2)
            return self.normalization(self.transformer(tokens))


    class MetadataEncoder(nn.Module):
        def __init__(self, input_features: int, embedding_dim: int = 128) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_features, embedding_dim),
                nn.SiLU(),
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )

        def forward(self, metadata):
            return self.network(metadata).unsqueeze(1)


    class ReferenceSpatialEncoder(nn.Module):
        def __init__(self, input_channels: int = 3, embedding_dim: int = 128) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Conv2d(input_channels, 32, 5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(64, embedding_dim, 3, stride=2, padding=1),
            )

        def forward(self, reference):
            features = self.network(reference)
            features = functional.adaptive_avg_pool2d(features, (16, 16))
            return features.flatten(2).transpose(1, 2)


    class ConditionEncoder(nn.Module):
        def __init__(
            self,
            electrical_channels: int,
            metadata_features: int,
            embedding_dim: int = 128,
            reference_channels: int = 3,
            transformer_layers: int = 2,
            electrical_attention_heads: int = 4,
        ) -> None:
            super().__init__()
            self.electrical = ElectricalEncoder(
                electrical_channels,
                embedding_dim,
                transformer_layers=transformer_layers,
                heads=electrical_attention_heads,
            )
            self.metadata = MetadataEncoder(metadata_features, embedding_dim)
            self.reference = ReferenceSpatialEncoder(reference_channels, embedding_dim)
            self.missing_reference = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        def forward(self, electrical, metadata, reference=None):
            tokens = [self.electrical(electrical), self.metadata(metadata)]
            if reference is None:
                tokens.append(self.missing_reference.expand(electrical.shape[0], -1, -1))
            else:
                tokens.append(self.reference(reference))
            return torch.cat(tokens, dim=1)


    class HarmonicAutoencoder(nn.Module):
        """Convolutional autoencoder for phase/intensity harmonic maps."""

        def __init__(self, map_channels: int, latent_channels: int = 8, base: int = 32) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(map_channels, base, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(base * 2), base * 2),
                nn.SiLU(),
                nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(base * 4), base * 4),
                nn.SiLU(),
                nn.Conv2d(base * 4, latent_channels, 3, padding=1),
            )
            self.decoder = nn.Sequential(
                nn.Conv2d(latent_channels, base * 4, 3, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(base * 4, base * 2, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(base * 2), base * 2),
                nn.SiLU(),
                nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1),
                nn.GroupNorm(_groups(base), base),
                nn.SiLU(),
                nn.Conv2d(base, map_channels, 3, padding=1),
            )

        def encode(self, maps):
            return self.encoder(maps)

        def decode(self, latent):
            return self.decoder(latent)

        def forward(self, maps):
            return self.decode(self.encode(maps))


    class TimeEmbedding(nn.Module):
        def __init__(self, dimension: int) -> None:
            super().__init__()
            self.dimension = dimension
            self.projection = nn.Sequential(
                nn.Linear(dimension, dimension * 4),
                nn.SiLU(),
                nn.Linear(dimension * 4, dimension),
            )

        def forward(self, timesteps):
            half = self.dimension // 2
            scale = math.log(10_000.0) / max(half - 1, 1)
            frequencies = torch.exp(
                -scale * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            )
            angles = timesteps.float()[:, None] * frequencies[None, :]
            embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
            if embedding.shape[-1] < self.dimension:
                embedding = functional.pad(embedding, (0, 1))
            return self.projection(embedding)


    class ResidualBlock(nn.Module):
        def __init__(self, input_channels: int, output_channels: int, time_dim: int) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(_groups(input_channels), input_channels)
            self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
            self.norm2 = nn.GroupNorm(_groups(output_channels), output_channels)
            self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
            self.time = nn.Linear(time_dim, output_channels * 2)
            self.skip = (
                nn.Identity()
                if input_channels == output_channels
                else nn.Conv2d(input_channels, output_channels, 1)
            )

        def forward(self, values, time_embedding):
            hidden = self.conv1(functional.silu(self.norm1(values)))
            scale, shift = self.time(time_embedding).chunk(2, dim=-1)
            hidden = self.norm2(hidden)
            hidden = hidden * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            hidden = self.conv2(functional.silu(hidden))
            return hidden + self.skip(values)


    class CrossAttention2d(nn.Module):
        def __init__(self, channels: int, condition_dim: int, heads: int = 4) -> None:
            super().__init__()
            self.normalization = nn.LayerNorm(channels)
            self.condition_normalization = nn.LayerNorm(condition_dim)
            self.to_condition = nn.Linear(condition_dim, channels)
            self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

        def forward(self, values, condition_tokens):
            batch, channels, height, width = values.shape
            query = values.flatten(2).transpose(1, 2)
            normalized_query = self.normalization(query)
            condition = self.to_condition(self.condition_normalization(condition_tokens))
            attended, _ = self.attention(normalized_query, condition, condition, need_weights=False)
            return (query + attended).transpose(1, 2).reshape(batch, channels, height, width)


    class ConditionalDenoiser(nn.Module):
        """Latent U-Net with cross-attention to electrical/metadata/reference tokens."""

        def __init__(
            self,
            latent_channels: int = 8,
            base: int = 64,
            condition_dim: int = 128,
            attention_heads: int = 4,
        ) -> None:
            super().__init__()
            time_dim = base * 4
            self.time = TimeEmbedding(time_dim)
            self.input = nn.Conv2d(latent_channels, base, 3, padding=1)
            self.down1 = ResidualBlock(base, base, time_dim)
            self.down2 = ResidualBlock(base, base * 2, time_dim)
            self.middle1 = ResidualBlock(base * 2, base * 4, time_dim)
            self.attention = CrossAttention2d(base * 4, condition_dim, attention_heads)
            self.middle2 = ResidualBlock(base * 4, base * 4, time_dim)
            self.up2 = ResidualBlock(base * 4 + base * 2, base * 2, time_dim)
            self.up1 = ResidualBlock(base * 2 + base, base, time_dim)
            self.output = nn.Sequential(
                nn.GroupNorm(_groups(base), base),
                nn.SiLU(),
                nn.Conv2d(base, latent_channels, 3, padding=1),
            )

        def forward(self, noisy_latent, timesteps, condition_tokens):
            time = self.time(timesteps)
            initial = self.input(noisy_latent)
            down1 = self.down1(initial, time)
            down2 = self.down2(functional.avg_pool2d(down1, 2), time)
            middle = self.middle1(functional.avg_pool2d(down2, 2), time)
            middle = self.attention(middle, condition_tokens)
            middle = self.middle2(middle, time)
            up2 = functional.interpolate(middle, size=down2.shape[-2:], mode="bilinear", align_corners=False)
            up2 = self.up2(torch.cat((up2, down2), dim=1), time)
            up1 = functional.interpolate(up2, size=down1.shape[-2:], mode="bilinear", align_corners=False)
            up1 = self.up1(torch.cat((up1, down1), dim=1), time)
            return self.output(up1)


    class LatentDiffusion(nn.Module):
        """Velocity-prediction diffusion process with deterministic DDIM sampling."""

        def __init__(self, denoiser: ConditionalDenoiser, timesteps: int = 1000) -> None:
            super().__init__()
            self.denoiser = denoiser
            self.timesteps = timesteps
            beta = torch.linspace(1e-4, 2e-2, timesteps, dtype=torch.float32)
            alpha = 1.0 - beta
            cumulative = torch.cumprod(alpha, dim=0)
            self.register_buffer("alpha_bar", cumulative)

        def _extract(self, values, timesteps, target):
            return values.gather(0, timesteps).reshape((-1,) + (1,) * (target.ndim - 1))

        def q_sample(self, clean, timesteps, noise=None):
            noise = torch.randn_like(clean) if noise is None else noise
            alpha = self._extract(self.alpha_bar, timesteps, clean)
            noisy = alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise
            velocity = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * clean
            return noisy, velocity

        def training_loss(self, clean_latent, condition_tokens):
            timesteps = torch.randint(
                0, self.timesteps, (clean_latent.shape[0],), device=clean_latent.device
            )
            noisy, target_velocity = self.q_sample(clean_latent, timesteps)
            predicted_velocity = self.denoiser(noisy, timesteps, condition_tokens)
            return functional.mse_loss(predicted_velocity, target_velocity)

        @torch.no_grad()
        def sample(self, shape, condition_tokens, steps: int = 50, device=None):
            device = device or condition_tokens.device
            latent = torch.randn(shape, device=device)
            schedule = torch.linspace(self.timesteps - 1, 0, steps, device=device).long()
            for index, timestep in enumerate(schedule):
                batch_time = timestep.expand(shape[0])
                velocity = self.denoiser(latent, batch_time, condition_tokens)
                alpha = self.alpha_bar[timestep]
                clean = alpha.sqrt() * latent - (1.0 - alpha).sqrt() * velocity
                noise = (1.0 - alpha).sqrt() * latent + alpha.sqrt() * velocity
                if index == len(schedule) - 1:
                    latent = clean
                else:
                    previous_alpha = self.alpha_bar[schedule[index + 1]]
                    latent = previous_alpha.sqrt() * clean + (1.0 - previous_alpha).sqrt() * noise
            return latent


    class ElectricalToDHM(nn.Module):
        """Complete condition encoder + harmonic autoencoder + latent diffusion model."""

        def __init__(
            self,
            map_channels: int,
            electrical_channels: int,
            metadata_features: int,
            latent_channels: int = 8,
            condition_dim: int = 128,
            reference_channels: int = 3,
            diffusion_timesteps: int = 1000,
            autoencoder_base: int = 32,
            denoiser_base: int = 64,
            transformer_layers: int = 2,
            attention_heads: int = 4,
        ) -> None:
            super().__init__()
            self.autoencoder = HarmonicAutoencoder(
                map_channels,
                latent_channels,
                base=autoencoder_base,
            )
            self.condition = ConditionEncoder(
                electrical_channels,
                metadata_features,
                condition_dim,
                reference_channels,
                transformer_layers,
                attention_heads,
            )
            denoiser = ConditionalDenoiser(
                latent_channels,
                denoiser_base,
                condition_dim,
                attention_heads,
            )
            self.diffusion = LatentDiffusion(denoiser, diffusion_timesteps)

        def diffusion_loss(self, target_maps, electrical, metadata, reference=None):
            latent = self.autoencoder.encode(target_maps)
            condition_tokens = self.condition(electrical, metadata, reference)
            return self.diffusion.training_loss(latent, condition_tokens)

        @torch.no_grad()
        def generate(self, electrical, metadata, latent_shape, reference=None, steps: int = 50):
            condition_tokens = self.condition(electrical, metadata, reference)
            latent = self.diffusion.sample(
                (electrical.shape[0], *latent_shape), condition_tokens, steps, electrical.device
            )
            return self.autoencoder.decode(latent)

else:

    class _TorchUnavailable:
        def __init__(self, *args, **kwargs) -> None:
            require_torch()


    ElectricalEncoder = _TorchUnavailable
    MetadataEncoder = _TorchUnavailable
    ReferenceSpatialEncoder = _TorchUnavailable
    ConditionEncoder = _TorchUnavailable
    HarmonicAutoencoder = _TorchUnavailable
    ConditionalDenoiser = _TorchUnavailable
    LatentDiffusion = _TorchUnavailable
    ElectricalToDHM = _TorchUnavailable
