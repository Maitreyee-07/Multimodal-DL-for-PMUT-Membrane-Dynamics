"""Physics/measurement-consistency losses for harmonic map training."""

from __future__ import annotations

from .models import TORCH_AVAILABLE, require_torch

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as functional


    def render_coefficient_tensor(coefficients, phase_positions):
        """Render [B, 2H, Y, X] C/S maps at requested phase positions."""

        if coefficients.shape[1] % 2:
            raise ValueError("coefficient channel count must be even (C/S pairs)")
        harmonics = coefficients.shape[1] // 2
        theta = phase_positions.to(coefficients.device, coefficients.dtype)
        rendered = torch.zeros(
            coefficients.shape[0],
            len(theta),
            *coefficients.shape[-2:],
            device=coefficients.device,
            dtype=coefficients.dtype,
        )
        for harmonic in range(1, harmonics + 1):
            cosine = coefficients[:, 2 * (harmonic - 1)]
            sine = coefficients[:, 2 * (harmonic - 1) + 1]
            rendered = rendered + cosine[:, None] * torch.cos(harmonic * theta)[None, :, None, None]
            rendered = rendered + sine[:, None] * torch.sin(harmonic * theta)[None, :, None, None]
        return rendered


    def circular_phase_loss(prediction, target, weight=None):
        loss = 1.0 - torch.cos(prediction - target)
        if weight is not None:
            loss = loss * weight
            return loss.sum() / weight.sum().clamp_min(1e-8)
        return loss.mean()


    def spatial_gradient_loss(prediction, target, weight=None):
        pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        loss_x = (pred_dx - target_dx).abs()
        loss_y = (pred_dy - target_dy).abs()
        if weight is not None:
            loss_x = loss_x * weight[..., :, 1:]
            loss_y = loss_y * weight[..., 1:, :]
        return loss_x.mean() + loss_y.mean()


    def periodic_temporal_loss(rendered_cycle):
        differences = torch.diff(rendered_cycle, dim=1, append=rendered_cycle[:, :1])
        curvature = torch.diff(differences, dim=1, append=differences[:, :1])
        return curvature.abs().mean()


    def harmonic_reconstruction_loss(
        predicted_coefficients,
        target_coefficients,
        phase_positions,
        *,
        membrane_weight=None,
        gradient_weight: float = 0.1,
        temporal_weight: float = 0.01,
    ):
        map_loss = functional.l1_loss(predicted_coefficients, target_coefficients)
        predicted_cycle = render_coefficient_tensor(predicted_coefficients, phase_positions)
        target_cycle = render_coefficient_tensor(target_coefficients, phase_positions)
        frame_loss = functional.l1_loss(predicted_cycle, target_cycle)
        gradient = spatial_gradient_loss(
            predicted_coefficients, target_coefficients, membrane_weight
        )
        temporal = periodic_temporal_loss(predicted_cycle)
        return map_loss + frame_loss + gradient_weight * gradient + temporal_weight * temporal

else:

    def _missing(*args, **kwargs):
        require_torch()


    render_coefficient_tensor = _missing
    circular_phase_loss = _missing
    spatial_gradient_loss = _missing
    periodic_temporal_loss = _missing
    harmonic_reconstruction_loss = _missing
