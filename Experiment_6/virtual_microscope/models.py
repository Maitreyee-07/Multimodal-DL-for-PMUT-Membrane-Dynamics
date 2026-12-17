"""Cross-modal model for predicting dynamic PMUT phase maps."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional


FEATURE_SETS = ("full", "electrical", "xy", "summaries", "voltage_frequency")


def _groups(channels: int) -> int:
    for candidate in (8, 4, 2, 1):
        if channels % candidate == 0:
            return candidate
    return 1


class Conv1dBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, 7, stride=stride, padding=3),
            nn.GroupNorm(_groups(output_channels), output_channels),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block(values)


class Conv2dBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(_groups(output_channels), output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(_groups(output_channels), output_channels),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block(values)


class ElectricalEncoder(nn.Module):
    """Encode the full normalized X/Y frequency sweep plus measured metadata."""

    def __init__(self, metadata_features: int, latent_dim: int = 48,
                 feature_set: str = "full", phase_encoding: str = "raw") -> None:
        super().__init__()
        if feature_set not in FEATURE_SETS:
            raise ValueError("Unknown feature set")
        if phase_encoding not in ("raw", "sincos"):
            raise ValueError("Unknown phase encoding")
        self.feature_set = feature_set
        self.phase_encoding = phase_encoding
        if phase_encoding == "sincos":
            metadata_features += 1
        self.waveform = nn.Sequential(
            Conv1dBlock(2, 16),
            Conv1dBlock(16, 24),
            Conv1dBlock(24, 32),
            Conv1dBlock(32, 48),
        )
        self.metadata = nn.Sequential(
            nn.Linear(metadata_features, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(48 * 2 + 32, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(96, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, electrical: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        if self.phase_encoding == "sincos":
            # Metadata index 5 is kept in radians by the normalization adapter.
            phase = metadata[:, 5:6]
            metadata = torch.cat((metadata[:, :5], torch.sin(phase), torch.cos(phase), metadata[:, 6:]), dim=1)
        if self.feature_set in ("summaries", "voltage_frequency"):
            electrical = torch.zeros_like(electrical)
        if self.feature_set == "xy":
            metadata = torch.zeros_like(metadata)
        elif self.feature_set == "electrical":
            metadata = torch.cat((torch.zeros_like(metadata[:, :2]), metadata[:, 2:]), dim=1)
        elif self.feature_set == "voltage_frequency":
            metadata = torch.cat((metadata[:, :2], torch.zeros_like(metadata[:, 2:])), dim=1)
        features = self.waveform(electrical)
        pooled = torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=1)
        metadata_features = self.metadata(metadata)
        return self.fusion(torch.cat((pooled, metadata_features), dim=1))


class DHMEncoder(nn.Module):
    """Encode all phase harmonic maps from one acquisition as one sample."""

    def __init__(self, map_channels: int = 6, latent_dim: int = 48) -> None:
        super().__init__()
        self.network = nn.Sequential(
            Conv2dBlock(map_channels, 16, stride=2),   # 100 -> 50
            Conv2dBlock(16, 24, stride=2),             # 50 -> 25
            Conv2dBlock(24, 32, stride=2),             # 25 -> 13
            Conv2dBlock(32, 48, stride=2),             # 13 -> 7
        )
        self.output = nn.Sequential(
            nn.Linear(48 * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        features = self.network(maps)
        pooled = torch.cat((features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1))), dim=1)
        return self.output(pooled)


class PhaseDecoder(nn.Module):
    """Decode a condition embedding into six 100x100 H=3 coefficient maps."""

    def __init__(self, latent_dim: int = 48, map_channels: int = 6) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 48 * 7 * 7),
            nn.SiLU(),
        )
        self.block_13 = Conv2dBlock(48, 40)
        self.block_25 = Conv2dBlock(40, 32)
        self.block_50 = Conv2dBlock(32, 24)
        self.block_100 = Conv2dBlock(24, 16)
        self.output = nn.Conv2d(16, map_channels, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        values = self.input(latent).reshape(latent.shape[0], 48, 7, 7)
        values = self.block_13(
            functional.interpolate(values, size=(13, 13), mode="bilinear", align_corners=False)
        )
        values = self.block_25(
            functional.interpolate(values, size=(25, 25), mode="bilinear", align_corners=False)
        )
        values = self.block_50(
            functional.interpolate(values, size=(50, 50), mode="bilinear", align_corners=False)
        )
        values = self.block_100(
            functional.interpolate(values, size=(100, 100), mode="bilinear", align_corners=False)
        )
        return self.output(values)


class VirtualMicroscope(nn.Module):
    """Electrical/DHM alignment encoders plus deterministic phase-map decoder."""

    def __init__(
        self,
        *,
        metadata_features: int,
        map_channels: int = 6,
        latent_dim: int = 48,
        projection_dim: int = 32,
        feature_set: str = "full",
        phase_encoding: str = "raw",
    ) -> None:
        super().__init__()
        self.electrical_encoder = ElectricalEncoder(metadata_features, latent_dim, feature_set, phase_encoding)
        self.dhm_encoder = DHMEncoder(map_channels, latent_dim)
        self.decoder = PhaseDecoder(latent_dim, map_channels)
        self.electrical_projection = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, projection_dim),
        )
        self.dhm_projection = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, projection_dim),
        )

    def electrical_latent(
        self, electrical: torch.Tensor, metadata: torch.Tensor
    ) -> torch.Tensor:
        return self.electrical_encoder(electrical, metadata)

    def dhm_latent(self, maps: torch.Tensor) -> torch.Tensor:
        return self.dhm_encoder(maps)

    def projected_electrical(self, latent: torch.Tensor) -> torch.Tensor:
        return functional.normalize(self.electrical_projection(latent), dim=1)

    def projected_dhm(self, latent: torch.Tensor) -> torch.Tensor:
        return functional.normalize(self.dhm_projection(latent), dim=1)

    def reconstruct_dhm(self, target_maps: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.dhm_latent(target_maps))

    def predict(self, electrical: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.electrical_latent(electrical, metadata))

    def forward(self, electrical: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.predict(electrical, metadata)

