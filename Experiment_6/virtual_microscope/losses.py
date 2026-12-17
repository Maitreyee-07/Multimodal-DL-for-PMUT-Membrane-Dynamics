"""Stage-1 alignment and Stage-2 virtual-microscope reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def render_harmonics(
    coefficients: torch.Tensor, phase_positions: torch.Tensor
) -> torch.Tensor:
    """Render [B,2H,Y,X] coefficients at [P] or [B,P] phase positions."""

    if coefficients.shape[1] % 2:
        raise ValueError("Coefficient channels must contain cosine/sine pairs")
    batch = coefficients.shape[0]
    if phase_positions.ndim == 1:
        phase_positions = phase_positions.unsqueeze(0).expand(batch, -1)
    if phase_positions.shape[0] != batch:
        raise ValueError("Phase-position batch does not match coefficient batch")
    result = torch.zeros(
        batch,
        phase_positions.shape[1],
        *coefficients.shape[-2:],
        dtype=coefficients.dtype,
        device=coefficients.device,
    )
    harmonics = coefficients.shape[1] // 2
    theta = phase_positions.to(coefficients.device, coefficients.dtype)
    for harmonic in range(1, harmonics + 1):
        cosine = coefficients[:, 2 * (harmonic - 1)]
        sine = coefficients[:, 2 * (harmonic - 1) + 1]
        result = result + cosine[:, None] * torch.cos(harmonic * theta)[..., None, None]
        result = result + sine[:, None] * torch.sin(harmonic * theta)[..., None, None]
    return result


def symmetric_contrastive_loss(
    electrical_embedding: torch.Tensor,
    dhm_embedding: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    logits = electrical_embedding @ dhm_embedding.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        functional.cross_entropy(logits, labels)
        + functional.cross_entropy(logits.T, labels)
    )


def masked_mean(values, mask=None):
    if mask is None:
        return values.mean()
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(values)
    selected = torch.where(mask, values, torch.zeros_like(values))
    return selected.sum() / mask.sum().clamp_min(1)


def masked_target(values, mask):
    return values if mask is None else torch.where(mask[:, None], values, torch.zeros_like(values))


def map_gradient_loss(prediction: torch.Tensor, target: torch.Tensor, mask=None) -> torch.Tensor:
    dx_prediction = prediction[..., :, 1:] - prediction[..., :, :-1]
    dx_target = target[..., :, 1:] - target[..., :, :-1]
    dy_prediction = prediction[..., 1:, :] - prediction[..., :-1, :]
    dy_target = target[..., 1:, :] - target[..., :-1, :]
    xmask = None if mask is None else mask[..., :, 1:] & mask[..., :, :-1]
    ymask = None if mask is None else mask[..., 1:, :] & mask[..., :-1, :]
    return masked_mean((dx_prediction - dx_target).abs(), xmask) + masked_mean((dy_prediction - dy_target).abs(), ymask)


def complex_phase_gradient_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask=None
) -> torch.Tensor:
    prediction_phasor = torch.stack((torch.cos(prediction), torch.sin(prediction)), dim=2)
    target_phasor = torch.stack((torch.cos(target), torch.sin(target)), dim=2)
    return map_gradient_loss(prediction_phasor, target_phasor, mask)


def stage1_loss(
    model,
    electrical: torch.Tensor,
    metadata: torch.Tensor,
    target: torch.Tensor,
    mask=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    electrical_latent = model.electrical_latent(electrical, metadata)
    target = masked_target(target, mask)
    dhm_latent = model.dhm_latent(target)
    reconstruction = model.decoder(dhm_latent)
    reconstruction_loss = masked_mean(functional.smooth_l1_loss(reconstruction, target, reduction="none"), mask)
    gradient_loss = map_gradient_loss(reconstruction, target, mask)
    latent_loss = functional.smooth_l1_loss(electrical_latent, dhm_latent.detach())
    contrastive = symmetric_contrastive_loss(
        model.projected_electrical(electrical_latent),
        model.projected_dhm(dhm_latent),
    )
    total = reconstruction_loss + 0.10 * gradient_loss + 0.35 * latent_loss + 0.20 * contrastive
    return total, {
        "total": total,
        "reconstruction": reconstruction_loss,
        "gradient": gradient_loss,
        "latent_alignment": latent_loss,
        "contrastive": contrastive,
    }


def virtual_microscope_loss(
    model,
    electrical: torch.Tensor,
    metadata: torch.Tensor,
    target_normalized: torch.Tensor,
    phase_positions: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    mask=None,
    *,
    use_latent_alignment: bool = True,
    use_cross_modal: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    electrical_latent = model.electrical_latent(electrical, metadata)
    prediction_normalized = model.decoder(electrical_latent)
    prediction = prediction_normalized * target_std + target_mean
    target_normalized = masked_target(target_normalized, mask)
    target = target_normalized * target_std + target_mean

    predicted_cycle = render_harmonics(prediction, phase_positions)
    target_cycle = render_harmonics(target, phase_positions)
    coefficient_loss = masked_mean(functional.smooth_l1_loss(prediction_normalized, target_normalized, reduction="none"), mask)
    circular_loss = masked_mean(1.0 - torch.cos(predicted_cycle - target_cycle), mask)
    gradient_loss = complex_phase_gradient_loss(predicted_cycle, target_cycle, mask)

    latent_loss = coefficient_loss.new_zeros(())
    if use_latent_alignment:
        target_dhm_latent = model.dhm_latent(target_normalized).detach()
        latent_loss = functional.smooth_l1_loss(electrical_latent, target_dhm_latent)
    cross_modal_loss = coefficient_loss.new_zeros(())
    if use_cross_modal:
        predicted_dhm_latent = model.dhm_latent(masked_target(prediction_normalized, mask))
        cross_modal_loss = (
            1.0
            - (
                model.projected_electrical(electrical_latent)
                * model.projected_dhm(predicted_dhm_latent)
            ).sum(dim=1)
        ).mean()

    total = (
        coefficient_loss
        + 0.50 * circular_loss
        + 0.08 * gradient_loss
        + 0.15 * latent_loss
        + 0.10 * cross_modal_loss
    )
    return total, {
        "total": total,
        "coefficient": coefficient_loss,
        "circular": circular_loss,
        "complex_gradient": gradient_loss,
        "latent_alignment": latent_loss,
        "cross_modal": cross_modal_loss,
    }
