"""Validated acquisition manifests and electrical-only artifact loading."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .data import Acquisition, METADATA_NAMES


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_electrical(path):
    """Read electrical NPZ without opening, looking up or requiring any DHM data."""
    with np.load(path, allow_pickle=False) as data:
        names = data["summary_names"].tolist()
        values = data["summary_features"]
        if len(names) != len(set(names)) or len(names) != len(values):
            raise ValueError("Duplicate or mismatched electrical feature names")
        summary = dict(zip(names, values))
        missing = set(METADATA_NAMES[2:]) - set(summary)
        if missing:
            raise ValueError(f"Missing electrical features: {sorted(missing)}")
        repeats = data["sweep_xy"].astype(np.float32)
        if repeats.ndim != 3 or repeats.shape[0] < 1 or repeats.shape[1:] != (2, 512):
            raise ValueError("sweep_xy must have shape [repetitions, 2, 512]")
        metadata = np.asarray([float(data["voltage_v"]), float(data["drive_frequency_hz"]),
                               *(summary[n] for n in METADATA_NAMES[2:])], dtype=np.float32)
        grid = data["detuning_hz"].astype(np.float64) if "detuning_hz" in data else None
        if not np.isfinite(repeats).all() or not np.isfinite(metadata).all():
            raise ValueError("Electrical inputs contain NaN/Inf (check apparent Q and source coverage)")
        if metadata[1] <= 0:
            raise ValueError("Drive frequency must be positive")
        if grid is not None and (grid.shape != (512,) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0)):
            raise ValueError("Detuning grid must contain 512 finite, increasing values")
    return repeats.mean(axis=0), metadata, grid


def _mask(root, entry, key, shape):
    spec = entry.get(key)
    if spec is None:
        return None, ""
    if not isinstance(spec, dict) or not spec.get("path") or not spec.get("provenance"):
        raise ValueError(f"{key} requires path and provenance")
    if key == "physical_mask" and spec.get("scope") not in ("fixed_reference", "training_calibration"):
        raise ValueError("Physical mask must declare fixed_reference or training_calibration scope")
    if spec.get("scope") == "training_calibration" and not spec.get("calibration_ids"):
        raise ValueError("Training calibration masks require calibration_ids")
    values = np.load(root / spec["path"], allow_pickle=False)
    if values.shape != shape or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{key} must be a binary NPY matching the target spatial shape")
    return values.astype(bool), json.dumps({key: spec}, sort_keys=True)


def load_manifest(path, *, mode="M1", harmonics=3):
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Manifest schema_version must be 1")
    records = []
    ids = set()
    for entry in payload["acquisitions"]:
        for key in ("condition_id", "group_id", "mode", "device_id", "session_id", "repetition_id",
                    "voltage_v", "voltage_convention", "drive_frequency_hz", "preprocessing_version",
                    "electrical_path", "phase_path"):
            if key not in entry or entry[key] == "":
                raise ValueError(f"Manifest acquisition missing {key}")
        identifier = entry["condition_id"]
        if not isinstance(entry["mode"], str) or not re.fullmatch(r"M[0-9]+", entry["mode"]):
            raise ValueError("Mode must be an identifier such as M1 or M2")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", identifier) or identifier in ids:
            raise ValueError(f"Duplicate or unsafe condition ID: {identifier}")
        ids.add(identifier)
        if mode not in (None, "all") and entry["mode"] != mode:
            continue
        electrical_path = path.parent / entry["electrical_path"]
        phase_path = path.parent / entry["phase_path"]
        waveform, metadata, grid = load_electrical(electrical_path)
        if grid is None:
            raise ValueError("Manifest acquisitions require detuning_hz in electrical artifacts")
        if not np.isclose(metadata[0], entry["voltage_v"], rtol=0, atol=1e-5) or not np.isclose(metadata[1], entry["drive_frequency_hz"], rtol=0, atol=0.1):
            raise ValueError(f"Manifest/electrical condition mismatch: {identifier}")
        with np.load(phase_path, allow_pickle=False) as phase:
            coefficients = phase["coefficients"].astype(np.float32)
            dc = phase["dc"].astype(np.float32)
            cycle = phase["cycle"].astype(np.float32)
            theta = phase["phase_positions_rad"].astype(np.float32)
            for key, expected in (("voltage_v", entry["voltage_v"]), ("drive_frequency_hz", entry["drive_frequency_hz"])):
                if key in phase and not np.isclose(float(phase[key]), expected, rtol=0, atol=0.1 if key == "drive_frequency_hz" else 1e-5):
                    raise ValueError(f"DHM/manifest {key} mismatch: {identifier}")
        if coefficients.shape != (2 * harmonics, 100, 100):
            raise ValueError("Current decoder requires [2H, 100, 100] coefficient maps")
        physical, p_info = _mask(path.parent, entry, "physical_mask", (100, 100))
        optical, o_info = _mask(path.parent, entry, "optical_mask", (100, 100))
        records.append(Acquisition(identifier, float(metadata[0]), waveform, metadata, coefficients, dc,
            cycle, theta, str(electrical_path.resolve()), str(phase_path.resolve()),
            mode=entry["mode"], group_id=entry["group_id"], device_id=entry["device_id"],
            session_id=entry["session_id"], repetition_id=str(entry["repetition_id"]),
            preprocessing_version=entry["preprocessing_version"], voltage_convention=entry["voltage_convention"],
            detuning_hz=grid, physical_mask=physical, optical_mask=optical,
            mask_provenance=json.dumps([p_info, o_info]) if p_info or o_info else "full_field"))
    validate_records(records)
    return sorted(records, key=lambda r: (r.mode, r.voltage_v, r.metadata[1], r.condition_id))


def validate_records(records):
    if not records:
        raise ValueError("No acquisitions selected")
    if len({r.condition_id for r in records}) != len(records):
        raise ValueError("Duplicate condition IDs")
    if len({r.electrical_path for r in records}) != len(records) or len({r.phase_path for r in records}) != len(records):
        raise ValueError("Source artifacts reused under different acquisition IDs")
    grids = {}
    physical_masks = {}
    for r in records:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", r.condition_id):
            raise ValueError("Unsafe condition ID")
        if r.metadata.shape != (11,) or r.electrical.shape != (2, 512):
            raise ValueError("Invalid electrical feature dimensions")
        if not r.mask.any():
            raise ValueError(f"Empty evaluation mask: {r.condition_id}")
        if r.physical_mask is not None:
            reference = physical_masks.setdefault((r.device_id, r.session_id), r.physical_mask)
            if not np.array_equal(reference, r.physical_mask):
                raise ValueError("Physical membrane mask must be fixed within a device/session")
        if r.dc.shape != r.coefficients.shape[-2:] or r.measured_cycle.shape != (len(r.phase_positions), *r.dc.shape):
            raise ValueError("DHM cycle, DC or phase-position dimensions are inconsistent")
        for array in (r.electrical, r.metadata, r.phase_positions, r.coefficients[:, r.mask], r.dc[r.mask], r.measured_cycle[:, r.mask]):
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite input/valid target pixels: {r.condition_id}")
        if r.detuning_hz is not None:
            grid = r.detuning_hz
            if grid.shape != (512,) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
                raise ValueError("Invalid detuning grid")
            if r.mode in grids and not np.allclose(grid, grids[r.mode], rtol=0, atol=0.1):
                raise ValueError(f"Inconsistent detuning grids within {r.mode}")
            grids[r.mode] = grid
    if len({r.preprocessing_version for r in records}) > 1 or len({r.voltage_convention for r in records}) > 1:
        raise ValueError("Mixed preprocessing versions or voltage conventions")
    if len({(r.coefficients.shape, r.measured_cycle.shape) for r in records}) > 1:
        raise ValueError("Inconsistent DHM shapes; resample to a common phase grid first")


def provenance(records):
    return [{"condition_id": r.condition_id, "group_id": r.group_id or r.condition_id,
             "mode": r.mode, "device_id": r.device_id, "session_id": r.session_id,
             "repetition_id": r.repetition_id, "preprocessing_version": r.preprocessing_version,
             "voltage_v": r.voltage_v, "drive_frequency_hz": float(r.metadata[1]),
             "voltage_convention": r.voltage_convention, "mask_provenance": r.mask_provenance,
             "mask_sha256": hashlib.sha256(r.mask.tobytes()).hexdigest(),
             "electrical_path": r.electrical_path, "phase_path": r.phase_path,
             "electrical_sha256": file_hash(r.electrical_path), "phase_sha256": file_hash(r.phase_path)} for r in records]
