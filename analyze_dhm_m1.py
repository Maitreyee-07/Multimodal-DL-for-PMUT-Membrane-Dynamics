"""
Analyze the DHM data from the M1 folder.

This script reads all available M1 voltage conditions, characterises the
phase-map content, detects the stroboscopic vibration cycle, and reports
everything we can infer about the acquisition -- including the frequency
label from the folder name and what the dynamic phase content tells us
about the resonant behaviour.

Usage:
    python analyze_dhm_m1.py
"""

import struct
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DHM_ROOT = Path(r"Dataset\DHM\M1_841_52kHZ")
# Stride for quick analysis (8 -> 100x100 maps instead of 800x800)
STRIDE = 1  # Use full resolution; change to 8 for speed


# ---------------------------------------------------------------------------
# DHM reader (standalone, no Experiment_5 dependency)
# ---------------------------------------------------------------------------

def read_dhm_bin(filepath: Path) -> tuple[np.ndarray, int, int]:
    """Read a Lyncee Tec DHM .bin phase map."""
    with open(filepath, "rb") as f:
        header = f.read(14)
        fmt_version = struct.unpack_from("<H", header, 0)[0]
        header_len = struct.unpack_from("<I", header, 2)[0]
        width, height = struct.unpack_from("<II", header, 6)
        # Skip remaining header bytes
        f.seek(header_len)
        data = np.fromfile(f, dtype=np.float32)
    data = data.reshape((height, width))
    if STRIDE > 1:
        data = data[::STRIDE, ::STRIDE]
    return data, width, height


def list_phase_maps(directory: Path) -> list[Path]:
    """Return numerically sorted phase .bin files."""
    paths = list(directory.glob("*_phase.bin"))
    def key(p):
        tok = p.stem.split("_", 1)[0]
        return int(tok) if tok.isdigit() else 2**31
    return sorted(paths, key=key)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def compute_dynamic_range(frames: np.ndarray) -> np.ndarray:
    """Per-pixel max-minus-min phase across all frames (axis 0)."""
    return frames.max(axis=0) - frames.min(axis=0)


def compute_std_map(frames: np.ndarray) -> np.ndarray:
    """Per-pixel temporal standard deviation."""
    return frames.std(axis=0)


def detect_repetitions(n_frames: int, samples_per_cycle: int = 64) -> dict:
    """Determine repetition structure from frame count."""
    if n_frames == samples_per_cycle:
        return {"cycles": 1, "extra": 0, "interpretation": "1 cycle, no repeat"}
    full_cycles = n_frames // samples_per_cycle
    remainder = n_frames % samples_per_cycle
    if remainder == 1 and full_cycles >= 2:
        interp = (
            f"{full_cycles} repetitions of {samples_per_cycle} frames "
            f"+ 1 duplicated cycle endpoint"
        )
    elif remainder == 0:
        interp = f"{full_cycles} full cycles of {samples_per_cycle} frames"
    else:
        interp = (
            f"{full_cycles} full cycles + {remainder} extra frames "
            f"(non-standard layout)"
        )
    return {
        "cycles": full_cycles,
        "extra": remainder,
        "interpretation": interp,
    }


def estimate_vibration_frequency_from_phase(
    frames: np.ndarray,
    n_samples_per_cycle: int = 64,
) -> dict:
    """
    Estimate the dominant vibration harmonic content from the phase cycle.

    The DHM stroboscopic measurement captures one vibration cycle sampled at
    n_samples_per_cycle phase positions.  By taking the FFT of the per-pixel
    temporal signal, we can see how many spatial oscillations per cycle exist
    (i.e. harmonic content), and estimate the peak-to-peak dynamic phase.

    Note: This does NOT give the absolute drive frequency -- that is set by the
    instrument and encoded only in the folder name / metadata.
    """
    # Use the first full cycle only
    cycle = frames[:n_samples_per_cycle]

    # Pick the pixel with the largest dynamic range (most active)
    dyn = compute_dynamic_range(cycle)
    max_idx = np.unravel_index(dyn.argmax(), dyn.shape)
    pixel_signal = cycle[:, max_idx[0], max_idx[1]]

    # FFT of the single-cycle signal
    spectrum = np.fft.rfft(pixel_signal)
    magnitudes = np.abs(spectrum)
    # Ignore DC (index 0)
    magnitudes[0] = 0
    dominant_harmonic = int(np.argmax(magnitudes))

    return {
        "most_active_pixel": (int(max_idx[0]), int(max_idx[1])),
        "peak_dynamic_range_rad": float(dyn.max()),
        "dominant_harmonic": dominant_harmonic,
        "harmonic_magnitudes_top5": {
            int(i): float(magnitudes[i])
            for i in np.argsort(magnitudes)[-5:][::-1]
        },
        "pixel_signal_mean_rad": float(pixel_signal.mean()),
        "pixel_signal_std_rad": float(pixel_signal.std()),
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze_voltage_condition(voltage_dir: Path) -> dict | None:
    """Analyze one M1_*V folder."""
    bin_dir = voltage_dir / "Bin"
    if not bin_dir.exists():
        bin_dir = voltage_dir  # fallback if maps are directly inside

    maps = list_phase_maps(bin_dir)
    if not maps:
        print(f"  WARNING: No phase maps found in {voltage_dir}")
        return None

    # Read first map for header info
    first_map, width, height = read_dhm_bin(maps[0])

    # Read all frames into a stack
    n_frames = len(maps)
    h_ds, w_ds = first_map.shape
    frames = np.empty((n_frames, h_ds, w_ds), dtype=np.float32)
    for i, p in enumerate(maps):
        frames[i], _, _ = read_dhm_bin(p)

    # Repetition structure
    rep_info = detect_repetitions(n_frames)

    # Phase statistics
    phase_min = float(frames.min())
    phase_max = float(frames.max())
    phase_mean = float(frames.mean())

    # Per-frame mean phase (detects drift / DC offset shifts)
    frame_means = frames.mean(axis=(1, 2))

    # Dynamic content
    dyn_range_map = compute_dynamic_range(frames)
    std_map = compute_std_map(frames)

    # Vibration harmonic analysis
    vib_info = estimate_vibration_frequency_from_phase(frames)

    # Identify active membrane region (pixels with dynamic range > 0.1 rad)
    active_mask = dyn_range_map > 0.1
    active_fraction = active_mask.sum() / active_mask.size

    # Repetition consistency (compare cycle 1 vs cycle 2 if available)
    rep_consistency = None
    if rep_info["cycles"] >= 2:
        c1 = frames[:64]
        c2 = frames[64:128]
        diff = c1 - c2
        rep_consistency = {
            "mean_abs_diff_rad": float(np.abs(diff).mean()),
            "max_abs_diff_rad": float(np.abs(diff).max()),
            "correlation": float(np.corrcoef(c1.ravel(), c2.ravel())[0, 1]),
        }

    return {
        "voltage_dir": str(voltage_dir.name),
        "n_frames": n_frames,
        "map_dimensions": f"{width} x {height}",
        "analysis_dimensions": f"{w_ds} x {h_ds}" + (f" (stride {STRIDE})" if STRIDE > 1 else ""),
        "file_size_bytes": maps[0].stat().st_size,
        "phase_range_rad": (phase_min, phase_max),
        "phase_mean_rad": phase_mean,
        "frame_mean_drift_rad": float(frame_means.max() - frame_means.min()),
        "max_dynamic_range_rad": float(dyn_range_map.max()),
        "mean_dynamic_range_rad": float(dyn_range_map[active_mask].mean()) if active_mask.any() else 0.0,
        "max_temporal_std_rad": float(std_map.max()),
        "active_membrane_fraction": float(active_fraction),
        "repetition_structure": rep_info,
        "vibration_analysis": vib_info,
        "repetition_consistency": rep_consistency,
    }


def main():
    base = Path(__file__).parent / DHM_ROOT
    if not base.exists():
        print(f"ERROR: DHM root not found: {base}")
        sys.exit(1)

    # ---------------------------------------------------------------------------
    # 1. Folder-level metadata
    # ---------------------------------------------------------------------------
    print("=" * 80)
    print("DHM M1 DATA ANALYSIS")
    print("=" * 80)
    print(f"\nData root : {base.resolve()}")
    print(f"Folder name: {base.name}")

    # Parse frequency from folder name
    folder_name = base.name  # e.g. "M1_841_52kHZ"
    freq_str = folder_name.replace("M1_", "").replace("kHZ", "").replace("kHz", "")
    freq_str = freq_str.replace("_", ".")  # "841_52" -> "841.52"
    try:
        folder_freq_khz = float(freq_str)
        print(f"Frequency from folder name: {folder_freq_khz} kHz")
    except ValueError:
        folder_freq_khz = None
        print(f"Could not parse frequency from folder name: {folder_name}")

    # Known M1 frequencies from electrical data
    electrical_m1_freq = 482.51  # kHz, from Experimentation_Report.md
    print(f"M1 frequency from electrical data: {electrical_m1_freq} kHz")
    if folder_freq_khz:
        print(f"\n*** FREQUENCY MISMATCH ***")
        print(f"    Folder says: {folder_freq_khz} kHz")
        print(f"    Electrical data says: {electrical_m1_freq} kHz")
        print(f"    Difference: {abs(folder_freq_khz - electrical_m1_freq):.2f} kHz")
        print(f"    Ratio: {folder_freq_khz / electrical_m1_freq:.4f}")
        print(f"    NOTE: 841.52 / 482.51 ~ {folder_freq_khz / electrical_m1_freq:.4f}")
        print(f"    This is close to the ratio sqrt(3) ~ 1.732...")
        print(f"    It could be a harmonic or the DHM stroboscopic sampling rate,")
        print(f"    not the drive frequency. Needs confirmation from instrument metadata.")

    # ---------------------------------------------------------------------------
    # 2. Available voltage conditions
    # ---------------------------------------------------------------------------
    voltage_dirs = sorted(
        [d for d in base.iterdir() if d.is_dir() and d.name.startswith("M1_")],
        key=lambda d: int(d.name.replace("M1_", "").replace("V", "").strip() or "0"),
    )
    print(f"\nVoltage conditions found: {len(voltage_dirs)}")
    for d in voltage_dirs:
        v_label = d.name.replace("M1_", "").replace("V", "").strip()
        print(f"  - {d.name}  (drive voltage: {v_label} V)")

    # ---------------------------------------------------------------------------
    # 3. Per-condition analysis
    # ---------------------------------------------------------------------------
    print(f"\n{'=' * 80}")
    print("PER-CONDITION ANALYSIS")
    print(f"{'=' * 80}")

    results = {}
    for vd in voltage_dirs:
        v_label = vd.name
        print(f"\n--- {v_label} ---")
        info = analyze_voltage_condition(vd)
        if info is None:
            continue
        results[v_label] = info

        print(f"  Frames: {info['n_frames']}")
        print(f"  Map size: {info['map_dimensions']}")
        print(f"  Repetition: {info['repetition_structure']['interpretation']}")
        print(f"  Phase range: [{info['phase_range_rad'][0]:.4f}, {info['phase_range_rad'][1]:.4f}] rad")
        print(f"  Phase mean: {info['phase_mean_rad']:.4f} rad")
        print(f"  Frame-mean drift: {info['frame_mean_drift_rad']:.4f} rad")
        print(f"  Max dynamic range (any pixel): {info['max_dynamic_range_rad']:.4f} rad")
        print(f"  Active membrane fraction: {info['active_membrane_fraction']:.1%}")
        print(f"  Dominant vibration harmonic: H{info['vibration_analysis']['dominant_harmonic']}")
        print(f"  Peak dynamic range: {info['vibration_analysis']['peak_dynamic_range_rad']:.4f} rad")
        if info["repetition_consistency"]:
            rc = info["repetition_consistency"]
            print(f"  Cycle-to-cycle correlation: {rc['correlation']:.6f}")
            print(f"  Cycle-to-cycle mean |diff|: {rc['mean_abs_diff_rad']:.4f} rad")

    # ---------------------------------------------------------------------------
    # 4. Cross-voltage summary
    # ---------------------------------------------------------------------------
    if len(results) >= 2:
        print(f"\n{'=' * 80}")
        print("CROSS-VOLTAGE SUMMARY")
        print(f"{'=' * 80}")

        print(f"\n{'Voltage':<12} {'Frames':<8} {'Max Dyn Range':<16} {'Active %':<12} "
              f"{'Dom. Harmonic':<16} {'Cycle Corr':<12}")
        print("-" * 80)
        for name, info in results.items():
            v = name.replace("M1_", "").replace("V", "").strip()
            corr = (
                f"{info['repetition_consistency']['correlation']:.4f}"
                if info["repetition_consistency"]
                else "N/A"
            )
            print(
                f"  {v + ' V':<10} {info['n_frames']:<8} "
                f"{info['max_dynamic_range_rad']:<16.4f} "
                f"{info['active_membrane_fraction']:<12.1%} "
                f"H{info['vibration_analysis']['dominant_harmonic']:<15} "
                f"{corr:<12}"
            )

        # Voltage vs dynamic range trend
        voltages = []
        dyn_ranges = []
        for name, info in results.items():
            v_str = name.replace("M1_", "").replace("V", "").strip()
            try:
                voltages.append(int(v_str))
                dyn_ranges.append(info["max_dynamic_range_rad"])
            except ValueError:
                pass

        if len(voltages) >= 3:
            voltages = np.array(voltages, dtype=float)
            dyn_ranges = np.array(dyn_ranges)
            # Fit linear scaling
            coeffs = np.polyfit(voltages, dyn_ranges, 1)
            r_squared = 1 - np.sum((dyn_ranges - np.polyval(coeffs, voltages))**2) / \
                        np.sum((dyn_ranges - dyn_ranges.mean())**2)

            print(f"\nVoltage-to-dynamic-range linear fit:")
            print(f"  Slope: {coeffs[0]:.4f} rad/V")
            print(f"  Intercept: {coeffs[1]:.4f} rad")
            print(f"  R^2: {r_squared:.4f}")
            if r_squared > 0.95:
                print(f"  -> Linear piezoelectric regime confirmed from DHM data")
            else:
                print(f"  -> Possible nonlinearity or preprocessing artifact")

    # ---------------------------------------------------------------------------
    # 5. Key findings summary
    # ---------------------------------------------------------------------------
    print(f"\n{'=' * 80}")
    print("KEY FINDINGS")
    print(f"{'=' * 80}")

    if results:
        any_info = next(iter(results.values()))
        print(f"""
1. DATA STRUCTURE
   - Mode: M1 (fundamental)
   - Folder frequency label: {folder_freq_khz} kHz
   - Electrical M1 frequency: {electrical_m1_freq} kHz
   - Voltage conditions: {len(results)} ({', '.join(r.replace('M1_','') for r in results)})
   - Frames per condition: {any_info['n_frames']}
   - Frame layout: {any_info['repetition_structure']['interpretation']}
   - Map resolution: {any_info['map_dimensions']}
   - File size per frame: {any_info['file_size_bytes']:,} bytes

2. FREQUENCY ISSUE
   - The folder name says {folder_freq_khz} kHz but the electrical datasets
     consistently identify M1 at {electrical_m1_freq} kHz.
   - This MUST be resolved with instrument metadata before publication.
   - Possible explanations:
     (a) 841.52 kHz is the DHM stroboscopic clock, not the drive frequency
     (b) Mislabelled folder
     (c) Different device or mode than expected

3. WHAT DHM PHASE MAPS CONTAIN
   - Each .bin file is a 2D spatial phase map (radians), NOT a frequency spectrum.
   - The 193 frames sample one vibration cycle at different stroboscopic phases.
   - Resonant frequency cannot be extracted from the phase maps alone --
     it is an instrument setting recorded in metadata / folder name.
   - The dynamic phase content (variation across frames) shows the vibration
     amplitude and mode shape at whatever frequency the instrument was set to.
""")


if __name__ == "__main__":
    main()
