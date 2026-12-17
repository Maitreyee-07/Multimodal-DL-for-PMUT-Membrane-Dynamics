"""Build acquisition-level electrical/DHM manifests and readiness reports."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from .dhm_io import read_dhm_header


MODE_PATTERN = re.compile(r"(M\d+)(?!\d)", re.IGNORECASE)
VOLTAGE_PATTERN = re.compile(r"(?:M\d+[_ -]+)?(\d+(?:\.\d+)?)V", re.IGNORECASE)
FREQUENCY_PATTERN = re.compile(r"M\d+[_ -]+(\d+)[_.](\d+)[kK][hH][zZ]")


@dataclass(frozen=True)
class AcquisitionRecord:
    condition_id: str
    mode_id: str
    voltage_v: float
    acquisition_directory: str
    phase_directory: str | None
    phase_file_count: int
    intensity_file_count: int
    hologram_file_count: int
    width: int | None
    height: int | None
    header_bytes: int | None
    samples_per_period: int
    repetitions: int
    expected_stored_frames: int
    duplicate_endpoint_detected: bool
    folder_frequency_hz: float | None
    canonical_frequency_hz: float | None
    frequency_conflict: bool
    sweep_workbook: str | None
    sweep_workbook_exists: bool
    fixed_workbook: str | None
    fixed_workbook_exists: bool
    has_strobo_timestamps: bool
    has_phase_monitor_timestamps: bool
    has_phase_bounds: bool
    has_strobo_setup: bool
    usable_for_phase_baseline: bool
    usable_for_phase_intensity_model: bool
    blocking_issues: str


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    source = Path(path).resolve()
    config = json.loads(source.read_text(encoding="utf-8"))
    project_root = (source.parent / config.get("project_root", "..")).resolve()
    return config, project_root


def _relative_or_absolute(root: Path, configured: str | None) -> Path | None:
    if configured is None:
        return None
    path = Path(configured)
    return path if path.is_absolute() else root / path


def _parse_folder_frequency(path: Path) -> float | None:
    for part in path.parts[::-1]:
        match = FREQUENCY_PATTERN.search(part)
        if match:
            return float(f"{match.group(1)}.{match.group(2)}") * 1000.0
    return None


def _mode_from_path(path: Path, dhm_root: Path) -> str | None:
    """Find a mode label in an acquisition name or one of its parent folders."""

    for part in path.relative_to(dhm_root).parts[::-1]:
        match = MODE_PATTERN.search(part)
        if match:
            return match.group(1).upper()
    return None


def _find_acquisition_directories(dhm_root: Path) -> list[Path]:
    directories: list[Path] = []
    for directory in dhm_root.rglob("*"):
        if not directory.is_dir():
            continue
        if VOLTAGE_PATTERN.fullmatch(directory.name) is None:
            continue
        if _mode_from_path(directory, dhm_root) is None:
            continue
        if any(directory.rglob("*.bin")):
            directories.append(directory)
    return sorted(set(directories))


def build_manifest(config_path: str | Path) -> list[AcquisitionRecord]:
    config, project_root = load_config(config_path)
    dhm_root = _relative_or_absolute(project_root, config["dhm_root"])
    if dhm_root is None or not dhm_root.exists():
        raise FileNotFoundError(f"DHM root does not exist: {dhm_root}")
    samples = int(config["samples_per_period"])
    repetitions = int(config["repetitions"])
    expected = samples * repetitions
    records: list[AcquisitionRecord] = []

    for acquisition in _find_acquisition_directories(dhm_root):
        mode_id = _mode_from_path(acquisition, dhm_root)
        voltage_match = VOLTAGE_PATTERN.fullmatch(acquisition.name)
        if mode_id is None or voltage_match is None:
            continue
        voltage_v = float(voltage_match.group(1))
        phase_files = sorted(acquisition.rglob("*_phase.bin"))
        intensity_files = sorted(acquisition.rglob("*_intensity.bin"))
        hologram_files = sorted(acquisition.rglob("*_hologram.bin"))
        all_files = list(acquisition.rglob("*.bin"))
        known = set(phase_files + intensity_files + hologram_files)
        hologram_count = len(hologram_files) + len([path for path in all_files if path not in known])
        header = read_dhm_header(phase_files[0]) if phase_files else None

        mode_config = config.get("modes", {}).get(mode_id, {})
        canonical_frequency = mode_config.get("frequency_hz")
        folder_frequency = _parse_folder_frequency(acquisition)
        conflict = bool(
            canonical_frequency is not None
            and folder_frequency is not None
            and abs(float(canonical_frequency) - folder_frequency) > 1.0
        )
        sweep_path = _relative_or_absolute(project_root, mode_config.get("sweep_workbook"))
        fixed_path = _relative_or_absolute(project_root, mode_config.get("fixed_workbook"))
        phase_count_valid = len(phase_files) in {samples, samples + 1, expected, expected + 1}

        metadata_names = {path.name.lower() for path in acquisition.rglob("*") if path.is_file()}
        issues: list[str] = []
        if not phase_files:
            issues.append("missing phase maps")
        elif not phase_count_valid:
            issues.append(f"unexpected phase count {len(phase_files)}")
        if not intensity_files:
            issues.append("missing intensity maps")
        if not any("hologram" in name for name in metadata_names) and hologram_count == 0:
            issues.append("missing holograms")
        for filename, label in (
            ("strobo_timestamps.txt", "stroboscopic timestamps"),
            ("phasemon_timestamps.txt", "phase-monitor timestamps"),
            ("phbounds.txt", "phase bounds"),
            ("strobosetup.xml", "stroboscopic setup"),
        ):
            if filename not in metadata_names:
                issues.append(f"missing {label}")
        if conflict:
            issues.append("folder frequency conflicts with documented mode frequency")
        if sweep_path is None or not sweep_path.exists():
            issues.append("missing processed electrical sweep")
        if fixed_path is None or not fixed_path.exists():
            issues.append("missing fixed-resonance electrical trace")

        frequency_pairing_approved = not conflict or bool(
            mode_config.get("frequency_alias_verified", False)
        )
        phase_ready = bool(
            phase_files
            and phase_count_valid
            and sweep_path is not None
            and sweep_path.exists()
            and canonical_frequency is not None
            and frequency_pairing_approved
        )
        multimodal_ready = bool(
            phase_ready
            and intensity_files
            and "strobo_timestamps.txt" in metadata_names
            and "strobosetup.xml" in metadata_names
        )
        records.append(
            AcquisitionRecord(
                condition_id=f"{mode_id}_{voltage_v:g}V",
                mode_id=mode_id,
                voltage_v=voltage_v,
                acquisition_directory=str(acquisition.resolve()),
                phase_directory=str(phase_files[0].parent.resolve()) if phase_files else None,
                phase_file_count=len(phase_files),
                intensity_file_count=len(intensity_files),
                hologram_file_count=hologram_count,
                width=header.width if header else None,
                height=header.height if header else None,
                header_bytes=header.header_bytes if header else None,
                samples_per_period=samples,
                repetitions=repetitions,
                expected_stored_frames=expected,
                duplicate_endpoint_detected=len(phase_files) in {samples + 1, expected + 1},
                folder_frequency_hz=folder_frequency,
                canonical_frequency_hz=float(canonical_frequency)
                if canonical_frequency is not None
                else None,
                frequency_conflict=conflict,
                sweep_workbook=str(sweep_path.resolve()) if sweep_path else None,
                sweep_workbook_exists=bool(sweep_path and sweep_path.exists()),
                fixed_workbook=str(fixed_path.resolve()) if fixed_path else None,
                fixed_workbook_exists=bool(fixed_path and fixed_path.exists()),
                has_strobo_timestamps="strobo_timestamps.txt" in metadata_names,
                has_phase_monitor_timestamps="phasemon_timestamps.txt" in metadata_names,
                has_phase_bounds="phbounds.txt" in metadata_names,
                has_strobo_setup="strobosetup.xml" in metadata_names,
                usable_for_phase_baseline=phase_ready,
                usable_for_phase_intensity_model=multimodal_ready,
                blocking_issues="; ".join(issues),
            )
        )
    return records


def write_manifest(records: list[AcquisitionRecord], output_directory: str | Path) -> tuple[Path, Path]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "acquisition_manifest.json"
    csv_path = output / "acquisition_manifest.csv"
    rows = [asdict(record) for record in records]
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def write_readiness_report(records: list[AcquisitionRecord], output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    modes = sorted({record.mode_id for record in records})
    phase_ready = sum(record.usable_for_phase_baseline for record in records)
    multimodal_ready = sum(record.usable_for_phase_intensity_model for record in records)
    phase_files = sum(record.phase_file_count for record in records)
    intensity_files = sum(record.intensity_file_count for record in records)
    frequency_conflicts = sum(record.frequency_conflict for record in records)
    lines = [
        "# Dataset readiness audit",
        "",
        "## Inventory",
        "",
        f"- Acquisition conditions found: {len(records)}",
        f"- Modes found: {', '.join(modes) if modes else 'none'}",
        f"- Phase maps found: {phase_files}",
        f"- Intensity maps found: {intensity_files}",
        f"- Conditions usable for a phase-only baseline: {phase_ready}",
        f"- Conditions usable for the requested phase+intensity model: {multimodal_ready}",
        f"- Folder/document frequency conflicts: {frequency_conflicts}",
        "",
        "## Interpretation",
        "",
        "A condition is phase-baseline usable when it has a valid complete phase sequence, a verified canonical frequency pairing, and a matching processed electrical sweep. It is not considered ready for the requested multimodal model until intensity and stroboscopic timing/setup metadata are also present.",
        "",
        "## Condition details",
        "",
        "| Condition | Phase | Intensity | Electrical | Folder frequency | Canonical frequency | Status |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for record in records:
        status = "phase baseline only" if record.usable_for_phase_baseline else "blocked"
        if record.usable_for_phase_intensity_model:
            status = "phase+intensity ready"
        lines.append(
            f"| {record.condition_id} | {record.phase_file_count} | "
            f"{record.intensity_file_count} | "
            f"{'yes' if record.sweep_workbook_exists else 'no'} | "
            f"{record.folder_frequency_hz or float('nan'):.0f} | "
            f"{record.canonical_frequency_hz or float('nan'):.0f} | {status} |"
        )
    lines.extend(
        [
            "",
            "## Blocking issues",
            "",
        ]
    )
    for record in records:
        lines.append(f"- **{record.condition_id}:** {record.blocking_issues or 'none'}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
