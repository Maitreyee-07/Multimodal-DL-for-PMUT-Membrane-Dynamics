"""Standalone electrical-only inference; no Acquisition or DHM loader used."""
from pathlib import Path
import json
import numpy as np
import torch
from .data import NormalizationStats, METADATA_NAMES
from .manifest import load_electrical, file_hash
from .metrics import render_harmonics
from .models import VirtualMicroscope


def predict_electrical(checkpoint_path, electrical_path, output_path, *, mode="M1",
                       phase_positions=None, device="cpu", preprocessing_version=None,
                       voltage_convention=None):
    output = Path(output_path)
    if output.suffix.lower() != ".npz":
        raise ValueError("Prediction output must end in .npz")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"Prediction already exists: {output}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    stats = NormalizationStats.from_json_dict(checkpoint["normalization"])
    if len(stats.target_mean) != checkpoint["model_config"]["map_channels"]:
        raise ValueError("Checkpoint target normalization does not match coefficient channels")
    waveform, metadata, grid = load_electrical(electrical_path)
    contract = checkpoint.get("input_contract")
    if contract:
        if contract["metadata_names"] != list(METADATA_NAMES):
            raise ValueError("Checkpoint feature order mismatch")
        if mode not in contract["modes"]:
            raise ValueError(f"Mode {mode} was not trained in this checkpoint")
        expected = contract["detuning_grids"].get(mode)
        if expected is not None and (grid is None or not np.allclose(grid, expected, rtol=0, atol=0.1)):
            raise ValueError("Electrical detuning grid differs from training")
        for key, supplied in (("preprocessing_version", preprocessing_version), ("voltage_convention", voltage_convention)):
            expected_value = contract[key]
            if expected_value not in ("legacy", "unspecified") and supplied != expected_value:
                raise ValueError(f"Supply matching {key}: {expected_value}")
    elif mode != "M1":
        raise ValueError("Legacy checkpoint has no multi-mode contract")
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False) if phase_positions is None else np.asarray(phase_positions)
    if theta.ndim != 1 or not theta.size or not np.isfinite(theta).all():
        raise ValueError("Requested phase positions must be a finite nonempty vector")
    model = VirtualMicroscope(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    with torch.no_grad():
        prediction = model.predict(torch.from_numpy(stats.normalize_electrical(waveform)[None]).to(device),
                                   torch.from_numpy(stats.normalize_metadata(metadata)[None]).to(device))[0].cpu().numpy()
    coefficients = stats.denormalize_target(prediction)
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("Non-finite prediction")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, predicted_coefficients=coefficients,
        predicted_dynamic_cycle=render_harmonics(coefficients, theta), phase_positions_rad=theta,
        voltage_v=metadata[0], drive_frequency_hz=metadata[1], mode=np.asarray(mode))
    output.with_suffix(".json").write_text(json.dumps({"electrical_path": str(Path(electrical_path).resolve()),
        "electrical_sha256": file_hash(electrical_path), "checkpoint_sha256": file_hash(checkpoint_path),
        "mode": mode, "target_dhm_required": False, "legacy_contract_unavailable": contract is None,
        "coordinate_system": None if contract is None else contract.get("coordinate_system"),
        "output": "dynamic phase in radians on the training pixel grid; no DC, lateral-scale, or displacement calibration"}, indent=2), encoding="utf-8")
    return output
