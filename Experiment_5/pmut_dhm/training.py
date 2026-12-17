"""Two-stage neural training utilities for prepared acquisition files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .models import TORCH_AVAILABLE, require_torch

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import Dataset

    from .losses import harmonic_reconstruction_loss


    @dataclass(frozen=True)
    class PreparedCondition:
        condition_id: str
        phase_path: str
        electrical_path: str
        metadata: tuple[float, ...]
        intensity_path: str | None = None
        reference_path: str | None = None


    class PreparedConditionDataset(Dataset):
        """One item per acquisition condition, never one item per DHM frame."""

        def __init__(self, conditions: Sequence[PreparedCondition], *, random_repeat: bool = False):
            self.conditions = list(conditions)
            self.random_repeat = random_repeat

        def __len__(self):
            return len(self.conditions)

        def __getitem__(self, index):
            condition = self.conditions[index]
            phase = np.load(condition.phase_path)
            targets = [phase["coefficients"].astype(np.float32)]
            phase_positions = phase["phase_positions_rad"].astype(np.float32)
            if condition.intensity_path is not None:
                intensity = np.load(condition.intensity_path)
                targets.append(intensity["coefficients"].astype(np.float32))
            target = np.concatenate(targets, axis=0)

            electrical = np.load(condition.electrical_path)
            repeats = electrical["sweep_xy"].astype(np.float32)
            if self.random_repeat:
                repeat_index = np.random.randint(repeats.shape[0])
                waveform = repeats[repeat_index]
            else:
                waveform = repeats.mean(axis=0)

            reference = np.empty((0,), dtype=np.float32)
            if condition.reference_path is not None:
                reference_data = np.load(condition.reference_path)
                reference = reference_data["reference"].astype(np.float32)
            return {
                "condition_id": condition.condition_id,
                "target": torch.from_numpy(target),
                "electrical": torch.from_numpy(waveform),
                "metadata": torch.tensor(condition.metadata, dtype=torch.float32),
                "reference": torch.from_numpy(reference),
                "phase_positions": torch.from_numpy(phase_positions),
            }


    def load_condition_index(path: str | Path) -> list[PreparedCondition]:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return [
            PreparedCondition(
                condition_id=row["condition_id"],
                phase_path=row["phase_path"],
                electrical_path=row["electrical_path"],
                metadata=tuple(float(value) for value in row["metadata"]),
                intensity_path=row.get("intensity_path"),
                reference_path=row.get("reference_path"),
            )
            for row in rows
        ]


    def _reference_or_none(batch, device):
        reference = batch.get("reference")
        if reference is None or reference.numel() == 0:
            return None
        return reference.to(device)


    def train_autoencoder_epoch(model, loader, optimizer, device) -> float:
        """Stage A: train only the harmonic autoencoder."""

        model.autoencoder.train()
        total = 0.0
        samples = 0
        for batch in loader:
            target = batch["target"].to(device)
            phase_positions = batch["phase_positions"][0].to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model.autoencoder(target)
            loss = harmonic_reconstruction_loss(reconstructed, target, phase_positions)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * target.shape[0]
            samples += target.shape[0]
        return total / max(samples, 1)


    def freeze_autoencoder(model) -> None:
        model.autoencoder.eval()
        for parameter in model.autoencoder.parameters():
            parameter.requires_grad_(False)


    def train_diffusion_epoch(model, loader, optimizer, device) -> float:
        """Stage B: train condition encoders and latent denoiser with frozen AE."""

        model.condition.train()
        model.diffusion.train()
        total = 0.0
        samples = 0
        for batch in loader:
            target = batch["target"].to(device)
            electrical = batch["electrical"].to(device)
            metadata = batch["metadata"].to(device)
            reference = _reference_or_none(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                latent = model.autoencoder.encode(target)
            tokens = model.condition(electrical, metadata, reference)
            loss = model.diffusion.training_loss(latent, tokens)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * target.shape[0]
            samples += target.shape[0]
        return total / max(samples, 1)


    @torch.no_grad()
    def evaluate_autoencoder(model, loader, device) -> float:
        model.autoencoder.eval()
        total = 0.0
        samples = 0
        for batch in loader:
            target = batch["target"].to(device)
            phase_positions = batch["phase_positions"][0].to(device)
            reconstructed = model.autoencoder(target)
            loss = harmonic_reconstruction_loss(reconstructed, target, phase_positions)
            total += float(loss) * target.shape[0]
            samples += target.shape[0]
        return total / max(samples, 1)

else:

    @dataclass(frozen=True)
    class PreparedCondition:
        condition_id: str
        phase_path: str
        electrical_path: str
        metadata: tuple[float, ...]
        intensity_path: str | None = None
        reference_path: str | None = None


    class PreparedConditionDataset:
        def __init__(self, *args, **kwargs):
            require_torch()


    def load_condition_index(*args, **kwargs):
        require_torch()


    def train_autoencoder_epoch(*args, **kwargs):
        require_torch()


    def freeze_autoencoder(*args, **kwargs):
        require_torch()


    def train_diffusion_epoch(*args, **kwargs):
        require_torch()


    def evaluate_autoencoder(*args, **kwargs):
        require_torch()
