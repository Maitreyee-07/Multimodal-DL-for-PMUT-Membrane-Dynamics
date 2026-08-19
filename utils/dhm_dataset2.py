"""
DHM Dataset 2 processing pipeline
==================================

Frequency-resolved stroboscopic DHM dataset (fixed 10 V, frequency swept
around each resonant mode). Turns raw phase .bin frames into, per frequency
point:

    - unwrapped, masked, calibrated displacement stack  w(x, y, t)
    - per-pixel sinusoid fit -> amplitude map A(x, y) and mechanical phase map phi(x, y)
    - scalar summary (max/mean displacement, repeatability)

...and across each set, a frequency-resolved "resonance curve" plus mode-shape
grids for visual inspection.

CONFIRMED FROM DIAGNOSTICS (do not re-guess these):
    - Files sit directly in <freq folder>/Bin/*.bin (NOT inside a zip).
    - Header size is not fixed a priori -- it's computed per file as
      filesize - (800*800*4). Measured as 23 bytes on real data.
    - Frequency folders are named e.g. "482.51k", "465k" -- bare number +
      unit letter, no "Hz" suffix, no space.
    - Set folder names on disk: "M1_bell", "M2_Bell", "M3-M4 Bell", "M5 Bell".
    - Each frequency folder has samples_per_period * repetitions + 1 files
      (e.g. 64*3 + 1 = 193 for Set 1). The +1 is an extra closing frame that
      duplicates phase-angle 0 (confirmed via autocorrelation: frames 0, 64,
      128, 192 all cluster around the same value, lag=64 autocorrelation of
      the unwrapped central-crop mean trace = 0.80). It is DROPPED -- only
      the first samples_per_period*repetitions files are used.
    - No intensity data was exported alongside phase, so the membrane mask
      is built from temporal variance of the phase stack instead of an
      intensity threshold (membrane pixels oscillate; background doesn't).

USAGE
-----
    python dhm_dataset2_pipeline.py --root "/path/to/Dataset 2" --set 1
    python dhm_dataset2_pipeline.py --root "/path/to/Dataset 2"   # all 4 sets

Quote --root if it contains spaces (yours does: "Optical Dataset/Dataset 2").
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.restoration import unwrap_phase
from skimage.filters import threshold_otsu

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------

IMAGE_SHAPE = (800, 800)          # rows, cols
PHASE_DTYPE = np.float32
CALIBRATION_NM_PER_RAD = 63.17    # displacement_nm = phase_rad * CALIBRATION_NM_PER_RAD
EXPECTED_DATA_BYTES = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * 4  # float32

SET_DEFINITIONS = {
    1: dict(mode="M1", folder_name="M1_bell", nominal_freq_hz=482.51e3,
            n_freq_points=9, samples_per_period=64, repetitions=3),
    2: dict(mode="M2", folder_name="M2_Bell", nominal_freq_hz=1006.52e3,
            n_freq_points=14, samples_per_period=8, repetitions=5),
    3: dict(mode="M3/M4", folder_name="M3-M4 Bell", nominal_freq_hz=(1.8426e6, 1.8817e6),
            n_freq_points=20, samples_per_period=64, repetitions=3),
    4: dict(mode="M5", folder_name="M5 Bell", nominal_freq_hz=2.2827e6,
            n_freq_points=8, samples_per_period=64, repetitions=3),
}

# Bare "482.51k" / "465k" style folder names.
FOLDER_FREQ_REGEX = re.compile(r"^(?P<freq>[\d.]+)\s*(?P<unit>k|K|m|M)?$")


def parse_frequency_from_folder(folder_name: str) -> float:
    m = FOLDER_FREQ_REGEX.match(folder_name.strip())
    if not m:
        raise ValueError(f"Could not parse frequency from folder name: {folder_name}")
    val = float(m.group("freq"))
    unit = (m.group("unit") or "k").lower()  # bare numbers default to kHz
    mult = {"k": 1e3, "m": 1e6}[unit]
    return val * mult


# ----------------------------------------------------------------------------
# Indexing
# ----------------------------------------------------------------------------

@dataclass
class AcquisitionFolder:
    set_id: int
    mode: str
    frequency_hz: float
    path: Path            # frequency-point folder, e.g. .../M1_bell/482.51k
    samples_per_period: int
    repetitions: int


def index_set(root: Path, set_id: int) -> list[AcquisitionFolder]:
    cfg = SET_DEFINITIONS[set_id]
    set_dir = root / cfg["folder_name"]
    if not set_dir.exists():
        raise FileNotFoundError(f"Expected set directory not found: {set_dir}")

    acquisitions = []
    for folder in sorted(p for p in set_dir.iterdir() if p.is_dir()):
        try:
            freq_hz = parse_frequency_from_folder(folder.name)
        except ValueError:
            print(f"  [skip] could not parse frequency for {folder}")
            continue
        acquisitions.append(AcquisitionFolder(
            set_id=set_id, mode=cfg["mode"], frequency_hz=freq_hz, path=folder,
            samples_per_period=cfg["samples_per_period"],
            repetitions=cfg["repetitions"],
        ))

    expected = cfg["n_freq_points"]
    if len(acquisitions) != expected:
        print(f"  [warning] Set {set_id}: expected {expected} frequency "
              f"folders, found {len(acquisitions)}")
    return sorted(acquisitions, key=lambda a: a.frequency_hz)


def list_frame_files(acq: AcquisitionFolder) -> list[Path]:
    """Ordered phase .bin files for one frequency point, truncated to
    exactly samples_per_period * repetitions (drops the trailing duplicate
    closing frame confirmed by the periodicity diagnostic)."""
    bin_dir = acq.path / "Bin"
    files = sorted(bin_dir.glob("*_phase.bin"))
    needed = acq.samples_per_period * acq.repetitions
    if len(files) < needed:
        print(f"  [warning] {bin_dir}: found only {len(files)} files, "
              f"need {needed}")
    elif len(files) > needed:
        extra = len(files) - needed
        print(f"  [info] {bin_dir}: {len(files)} files found, using first "
              f"{needed} (dropping {extra} trailing closing frame(s))")
    return files[:needed]


# ----------------------------------------------------------------------------
# Reading + cleaning
# ----------------------------------------------------------------------------

def read_phase_bin(path: Path, shape: tuple[int, int] = IMAGE_SHAPE) -> np.ndarray:
    """Read one phase frame, skipping a per-file computed header
    (filesize - width*height*4 bytes). Confirmed 23 bytes on real data but
    computed fresh each time rather than hardcoded, in case it ever varies."""
    raw = path.read_bytes()
    header_bytes = len(raw) - EXPECTED_DATA_BYTES
    if header_bytes < 0:
        raise ValueError(f"{path}: file smaller than expected image data "
                          f"({len(raw)} bytes, need >= {EXPECTED_DATA_BYTES})")
    data = np.frombuffer(raw, dtype=PHASE_DTYPE, offset=header_bytes)
    return data.reshape(shape).copy()


def clean_phase_frame_precomputed(unwrapped: np.ndarray, mask: np.ndarray,
                                   background_value: float) -> np.ndarray:
    """Reference-subtract (background median) -> mask (NaN outside)."""
    out = unwrapped - background_value
    out[~mask] = np.nan
    return out


# ----------------------------------------------------------------------------
# Per-pixel sinusoid fit -> amplitude / mechanical-phase maps
# ----------------------------------------------------------------------------

def fit_sinusoid_stack(phase_stack: np.ndarray,
                        theta: np.ndarray,
                        mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    phase_stack: (N, H, W) frames w(x, y, t_k) for one repetition. Can be
        raw wrapped phase OR unwrapped/calibrated displacement -- the fit
        itself doesn't care, as long as no pixel's true signal actually
        wraps around within the stack (true for real membrane deflection
        when working in raw radians, since |phase| < pi by construction).
    theta: (N,) vibration-cycle phase angles in radians (0, 2*pi/N, ...).
    mask: optional (H, W) bool array. If given, only pixels inside are fit
        (huge speedup vs fitting all 640,000 background pixels too).

    Fits w = A*cos(theta) + B*sin(theta) per pixel via least squares, i.e.
    w(x,y,t) = A(x,y)*cos(theta + phi(x,y)).

    Returns amplitude_map (H,W), phase_map (H,W) in (-pi, pi], and
    residual_map (H,W) = RMS fit residual (low = clean periodic signal,
    high = doesn't look like a single sinusoid -- i.e. probably noise).
    """
    n, h, w = phase_stack.shape
    design = np.stack([np.cos(theta), np.sin(theta)], axis=1)  # (N, 2)
    flat = phase_stack.reshape(n, h * w)                       # (N, H*W)

    valid_cols = ~np.isnan(flat).any(axis=0)
    if mask is not None:
        valid_cols &= mask.reshape(-1)

    coeffs = np.full((2, h * w), np.nan)
    residual = np.full(h * w, np.nan)
    if valid_cols.any():
        sol, *_ = np.linalg.lstsq(design, flat[:, valid_cols], rcond=None)
        coeffs[:, valid_cols] = sol
        fitted = design @ sol
        residual[valid_cols] = np.sqrt(np.mean((flat[:, valid_cols] - fitted) ** 2, axis=0))

    a_coef, b_coef = coeffs[0], coeffs[1]
    amplitude = np.sqrt(a_coef ** 2 + b_coef ** 2).reshape(h, w)
    phase = np.arctan2(-b_coef, a_coef).reshape(h, w)
    return amplitude, phase, residual.reshape(h, w)





def build_membrane_mask_from_raw_fit(raw_wrapped_stack: np.ndarray, theta: np.ndarray,
                                      dilate_iterations: int = 8,
                                      smooth_sigma: float = 4.0,
                                      residual_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Locate the membrane WITHOUT spatially unwrapping the frame first.
    Spatial 2D unwrap_phase is unstable over large noisy/incoherent
    background regions (common outside the membrane) and can produce
    runaway artifacts with huge variance -- exactly the kind of thing that
    fools a naive "threshold the temporal variance" mask into picking a
    handful of artifact pixels instead of the real membrane.

    Instead: fit the cos/sin model directly to the RAW WRAPPED phase, and
    threshold on FIT RESIDUAL, not amplitude. This distinction matters:
    with few samples per period, a fully random background pixel can by
    chance produce a LARGER apparent fit amplitude than a real membrane
    pixel with small physical displacement (verified on synthetic data:
    noise-amplitude ~1.1 rad vs real membrane-amplitude ~0.3 rad, backwards
    from what you'd naively expect). Residual doesn't have this problem --
    a genuinely oscillating pixel traces a clean periodic curve (residual
    ~0.02) while random per-frame noise fits a sinusoid terribly
    (residual ~1.5, a ~100x gap in the tested case). Otsu on the residual
    map is used since it separates cleanly bimodal signal-vs-noise.

    The raw Otsu+dilate boundary is jagged (blocky morphological-op edges,
    pixel-level speckle from the threshold), and unwrap_phase can be
    locally unstable right on a jagged mask boundary -- this shows up as
    small notch/blob artifacts sitting right at the mask edge on real data.
    A Gaussian-blur-then-rethreshold pass smooths the contour into a
    physically plausible shape before it's used for unwrapping.

    Returns (mask, amplitude_map, residual_map) -- inspect the latter two
    if the mask still looks wrong; residual_map is the map actually being
    thresholded.

    residual_threshold: if given, used directly instead of any automatic
    method. IMPORTANT: automatic bimodal separation (Otsu, and a log-scale
    valley-finder that was tried and rejected) both proved unreliable on
    real data here -- the background population sits as a subtle shoulder
    on the tail of the real-signal population, not a cleanly separated
    peak, so no automatic threshold should be trusted blindly. Inspect
    set<N>_mask_sanity_check.png's residual histogram yourself, read off
    where the valley actually is, and pass that value in. Falls back to
    Otsu (with a loud warning) only if nothing is supplied.
    """
    amp, _phase, resid = fit_sinusoid_stack(raw_wrapped_stack, theta)

    valid = ~np.isnan(resid)
    if residual_threshold is not None:
        thresh = residual_threshold
    else:
        thresh = threshold_otsu(resid[valid])
        print(f"  [warning] no manual residual_threshold given -- using Otsu "
              f"({thresh:.3f}), which has been shown to be unreliable on this "
              f"kind of unbalanced histogram. Inspect the residual histogram "
              f"in the mask sanity-check plot and pass an explicit threshold.")
    candidate = valid & (resid < thresh)
    candidate = ndimage.binary_closing(candidate, iterations=3)
    candidate = ndimage.binary_opening(candidate, iterations=3)

    labeled, n = ndimage.label(candidate)
    if n == 0:
        print("  [warning] no candidate membrane region found from residual "
              "thresholding -- inspect residual_map manually")
        return candidate, amp, resid
    if n > 1:
        sizes = ndimage.sum(candidate, labeled, range(1, n + 1))
        keep_label = np.argmax(sizes) + 1
        candidate = labeled == keep_label

    # Dilate: amplitude (and thus fit quality) fades toward the membrane
    # edge and to ~0 at any nodal line, so the low-residual core alone will
    # under-cover the true membrane extent. Grow outward before this gets
    # used as the boundary for spatial unwrapping.
    mask = ndimage.binary_dilation(candidate, iterations=dilate_iterations)
    return mask, amp, resid


def unwrap_within_mask(raw_phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Spatially unwrap only inside `mask`.

    IMPORTANT: real device masks are often multiply-connected (e.g. a
    frame/bridge structure with open window holes, not a solid disc).
    unwrap_phase on a masked array over a domain WITH HOLES is extremely
    slow / can effectively hang (measured: 0.07s for a solid disc mask vs.
    still not finished after 90s for a holey mask of the same size) and is
    exactly what produced the seam/notch artifacts seen near resonance,
    where large phase gradients make the topology issue bite hardest.

    Fix: temporarily fill the holes (binary_fill_holes) so the region being
    unwrapped is simply-connected, with hole pixels populated by
    nearest-neighbor extrapolation purely for unwrap continuity. Unwrap
    that simply-connected region, then discard the filled-in hole pixels
    and restore the true mask. Verified on synthetic multiply-connected
    data: 0.22s (vs. hanging) and exact recovery of ground truth phase.
    """
    super_mask = ndimage.binary_fill_holes(mask)
    holes = super_mask & ~mask

    if holes.any():
        # nearest-neighbor extrapolation into the holes, for continuity
        # during unwrap only -- these values are discarded afterward
        fill_source = np.where(mask, raw_phase, 0.0)
        nn_index = ndimage.distance_transform_edt(holes, return_distances=False,
                                                    return_indices=True)
        filled_holes = fill_source[tuple(nn_index)]
        raw_phase_filled = np.where(holes, filled_holes, raw_phase)
    else:
        raw_phase_filled = raw_phase

    masked = np.ma.masked_array(raw_phase_filled, mask=~super_mask)
    unwrapped_super = unwrap_phase(masked)
    unwrapped_super = np.ma.filled(unwrapped_super, np.nan)

    return np.where(mask, unwrapped_super, np.nan)


def _unwrap_temporal(unwrapped_stack: np.ndarray) -> np.ndarray:
    """Enforce frame-to-frame phase continuity per pixel via 1D unwrap
    along the time (frame) axis. Fixes the independent-2D-unwrap-per-frame
    ambiguity (each frame's absolute additive 2*pi offset can otherwise
    differ from its neighbors -- see process_acquisition for why). NaN
    (outside-mask) pixels pass through unaffected."""
    n, h, w = unwrapped_stack.shape
    flat = unwrapped_stack.reshape(n, h * w)
    valid_cols = ~np.isnan(flat).any(axis=0)
    out = flat.copy()
    if valid_cols.any():
        out[:, valid_cols] = np.unwrap(flat[:, valid_cols], axis=0)
    return out.reshape(n, h, w)


# ----------------------------------------------------------------------------
# Per-acquisition-folder processing
# ----------------------------------------------------------------------------

def process_acquisition(acq: AcquisitionFolder, mask: np.ndarray | None,
                         reference: np.ndarray | None = None,
                         residual_threshold: float | None = None) -> dict:
    """Process one frequency point across all repetitions.

    Order matters: the membrane mask is found from the RAW WRAPPED phase
    (via a per-pixel sinusoid fit -- see build_membrane_mask_from_raw_fit),
    BEFORE any spatial unwrapping happens. Spatial unwrap_phase is unstable
    over noisy background regions and produces artifacts that a naive
    variance threshold can mistake for signal; fitting on wrapped data
    sidesteps that entirely. Only after the mask is known do we spatially
    unwrap, and only within (a dilated version of) that masked region.

    If mask is None, it's derived fresh from this acquisition's first
    repetition. Otherwise the given mask is reused across a set (faster,
    keeps ROI consistent) -- fine as long as alignment doesn't drift
    between frequency points.

    residual_threshold: passed straight to build_membrane_mask_from_raw_fit.
    Leave as None to get Otsu's (shown-to-be-unreliable-here) default, or
    set it after reading the valley off set<N>_mask_sanity_check.png
    yourself -- see that function's docstring for why this isn't automated.
    """
    files = list_frame_files(acq)
    n_frames = acq.samples_per_period
    n_reps = acq.repetitions
    theta = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)

    raw_reps_wrapped = []
    for r in range(n_reps):
        rep_files = files[r * n_frames:(r + 1) * n_frames]
        raw_reps_wrapped.append(np.stack([read_phase_bin(f) for f in rep_files]))

    diagnostics = {}
    if mask is None:
        mask, amp_diag, resid_diag = build_membrane_mask_from_raw_fit(
            raw_reps_wrapped[0], theta, residual_threshold=residual_threshold)
        diagnostics = dict(raw_fit_amplitude=amp_diag, raw_fit_residual=resid_diag)

    rep_amplitudes, rep_phases, rep_max_disp, rep_mean_disp = [], [], [], []
    for raw_wrapped_stack in raw_reps_wrapped:
        unwrapped_stack = np.stack([
            unwrap_within_mask(frame, mask) for frame in raw_wrapped_stack
        ])
        # Each frame above was spatially unwrapped INDEPENDENTLY, and 2D
        # unwrap only recovers phase up to an unknown additive integer
        # multiple of 2*pi -- nothing so far forces that integer to be the
        # SAME across frames. Confirmed on synthetic data: frames can land
        # on offsets differing by whole multiples of 2*pi from each other,
        # which corrupts the per-pixel sinusoid fit badly (amplitude
        # correlation with ground truth flipped sign in testing).
        # Fix: enforce temporal continuity per pixel via 1D unwrap along
        # the frame axis. This is valid as long as the true physical change
        # between CONSECUTIVE frames stays under pi radians, which holds
        # for samples_per_period=64 (this dataset) even at max observed
        # displacement (~1170 nm / 63.17 nm-per-rad ~= 18.5 rad peak
        # amplitude -> worst-case inter-frame step ~1.8 rad, comfortably
        # under pi). It would NOT hold for the coarser Set 2 (8 samples/
        # period) at similarly large amplitudes -- inspect Set 2 results
        # with extra care for exactly this reason.
        unwrapped_stack = _unwrap_temporal(unwrapped_stack)

        masked_stack = unwrapped_stack - np.nanmedian(unwrapped_stack[:, mask])
        displacement_stack_nm = masked_stack * CALIBRATION_NM_PER_RAD

        amp_map, phase_map, _resid = fit_sinusoid_stack(displacement_stack_nm, theta, mask=mask)
        rep_amplitudes.append(amp_map)
        rep_phases.append(phase_map)
        rep_max_disp.append(np.nanmax(amp_map))
        rep_mean_disp.append(np.nanmean(amp_map))

    amp_stack = np.stack(rep_amplitudes)
    phase_stack = np.stack(rep_phases)

    return dict(
        set_id=acq.set_id,
        mode=acq.mode,
        frequency_hz=acq.frequency_hz,
        amplitude_map_mean=np.nanmean(amp_stack, axis=0),
        amplitude_map_std=np.nanstd(amp_stack, axis=0),
        phase_map_mean=np.nanmean(phase_stack, axis=0),
        max_displacement_nm=float(np.mean(rep_max_disp)),
        max_displacement_nm_std=float(np.std(rep_max_disp)),
        mean_displacement_nm=float(np.mean(rep_mean_disp)),
        mask=mask,
        **diagnostics,
    )


# ----------------------------------------------------------------------------
# Set-level analysis
# ----------------------------------------------------------------------------

def build_resonance_curve(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([
        dict(frequency_hz=r["frequency_hz"],
             max_displacement_nm=r["max_displacement_nm"],
             max_displacement_nm_std=r["max_displacement_nm_std"],
             mean_displacement_nm=r["mean_displacement_nm"])
        for r in results
    ]).sort_values("frequency_hz").reset_index(drop=True)
    return df


def plot_resonance_curve(df: pd.DataFrame, set_id: int, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(df.frequency_hz / 1e3, df.max_displacement_nm,
                yerr=df.max_displacement_nm_std, marker="o", capsize=3)
    ax.set_xlabel("Drive frequency (kHz)")
    ax.set_ylabel("Max displacement amplitude (nm)")
    ax.set_title(f"Set {set_id}: displacement vs. frequency")
    fig.tight_layout()
    fig.savefig(out_dir / f"set{set_id}_resonance_curve.png", dpi=150)
    plt.close(fig)


def plot_mode_shape_grid(results: list[dict], set_id: int, out_dir: Path) -> None:
    """IMPORTANT: uses a SHARED color scale (vmin=0, vmax=global max) across
    every panel. Per-panel auto-scaling (matplotlib's default) makes small
    off-resonance signals visually indistinguishable from large on-resonance
    ones -- every panel would look equally "hot" regardless of actual
    magnitude, which is actively misleading when comparing across frequency."""
    results = sorted(results, key=lambda r: r["frequency_hz"])
    n = len(results)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))

    global_vmax = np.nanmax([np.nanmax(r["amplitude_map_mean"]) for r in results])

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, r in zip(axes, results):
        im = ax.imshow(r["amplitude_map_mean"], cmap="inferno", vmin=0, vmax=global_vmax)
        ax.set_title(f"{r['frequency_hz']/1e3:.1f} kHz", fontsize=9)
        ax.axis("off")
    for ax in axes[len(results):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02,
                      label="displacement amplitude (nm)")
    fig.suptitle(f"Set {set_id}: amplitude-map evolution across frequency "
                 f"(shared color scale, 0-{global_vmax:.0f} nm)")
    fig.savefig(out_dir / f"set{set_id}_mode_shape_grid.png", dpi=150)
    plt.close(fig)


def plot_repeatability_grid(results: list[dict], set_id: int, out_dir: Path) -> None:
    """Plots amplitude_map_std (spread ACROSS REPETITIONS) with a shared
    scale, same layout as the mode-shape grid. This is the key diagnostic
    for telling real-but-small physical signal apart from a processing
    artifact: a genuine repeatable mechanical effect gives LOW std (same
    result every repetition), while a leftover unwrap/fit issue tends to
    vary rep-to-rep and shows up as HIGH std, often concentrated in the
    same place as a suspicious amplitude feature."""
    results = sorted(results, key=lambda r: r["frequency_hz"])
    n = len(results)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))

    global_vmax = np.nanmax([np.nanmax(r["amplitude_map_std"]) for r in results])

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, r in zip(axes, results):
        im = ax.imshow(r["amplitude_map_std"], cmap="inferno", vmin=0, vmax=global_vmax)
        ax.set_title(f"{r['frequency_hz']/1e3:.1f} kHz", fontsize=9)
        ax.axis("off")
    for ax in axes[len(results):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02,
                      label="amplitude std across repetitions (nm)")
    fig.suptitle(f"Set {set_id}: rep-to-rep repeatability (shared color scale, "
                 f"0-{global_vmax:.0f} nm) -- high std = suspect artifact, not signal")
    fig.savefig(out_dir / f"set{set_id}_repeatability_grid.png", dpi=150)
    plt.close(fig)


def plot_mask_sanity_check(mask: np.ndarray, set_id: int, out_dir: Path,
                            amp_diag: np.ndarray | None = None,
                            resid_diag: np.ndarray | None = None,
                            used_threshold: float | None = None) -> None:
    """Always inspect this before trusting anything downstream -- the mask
    is a heuristic, not a certainty. If the mask looks wrong, the amplitude
    and residual panels (if provided) show the raw signal it was
    thresholded from.

    The residual HISTOGRAM panel is the most important one for answering
    "is the mask excluding real membrane signal, or genuine background?"
    Automatic bimodal separation (Otsu, and a log-scale valley-finder) were
    both tested and found unreliable on this data -- the background
    population sits as a subtle shoulder on the real-signal population's
    tail, not a cleanly separated peak. READ THE VALLEY LOCATION YOURSELF
    from this histogram and pass it to run_set(..., residual_threshold=...)
    if the default (Otsu, shown for reference) looks wrong."""
    n_panels = 1 + (amp_diag is not None) + (resid_diag is not None) * 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    axes = np.atleast_1d(axes)

    axes[0].imshow(mask, cmap="gray")
    axes[0].set_title(f"Set {set_id}: membrane mask")
    axes[0].axis("off")

    i = 1
    if amp_diag is not None:
        im = axes[i].imshow(amp_diag, cmap="viridis")
        axes[i].set_title("raw-fit amplitude (pre-mask)")
        axes[i].axis("off")
        fig.colorbar(im, ax=axes[i], fraction=0.046)
        i += 1
    if resid_diag is not None:
        im = axes[i].imshow(resid_diag, cmap="magma")
        axes[i].set_title("raw-fit residual (pre-mask)")
        axes[i].axis("off")
        fig.colorbar(im, ax=axes[i], fraction=0.046)
        i += 1

        valid_resid = resid_diag[~np.isnan(resid_diag)]
        otsu_thresh = threshold_otsu(valid_resid)
        axes[i].hist(valid_resid, bins=200, color="steelblue")
        axes[i].axvline(otsu_thresh, color="gray", linestyle=":",
                         label=f"Otsu = {otsu_thresh:.3f}")
        if used_threshold is not None and abs(used_threshold - otsu_thresh) > 1e-6:
            axes[i].axvline(used_threshold, color="red", linestyle="--",
                             label=f"used (manual) = {used_threshold:.3f}")
        axes[i].set_yscale("log")
        axes[i].set_xlabel("fit residual")
        axes[i].set_ylabel("pixel count (log scale)")
        axes[i].set_title("residual histogram -- read the valley yourself,\n"
                           "pass it as residual_threshold if Otsu looks wrong")
        axes[i].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / f"set{set_id}_mask_sanity_check.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def run_set(root: Path, set_id: int, out_dir: Path,
            residual_threshold: float | None = None) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    acquisitions = index_set(root, set_id)

    results = []
    shared_mask = None
    for i, acq in enumerate(acquisitions):
        print(f"Processing set {set_id}, {acq.frequency_hz/1e3:.2f} kHz ...")
        r = process_acquisition(acq, mask=shared_mask, residual_threshold=residual_threshold)
        if i == 0:
            shared_mask = r["mask"]          # reuse the first mask for the rest of the set
            plot_mask_sanity_check(
                shared_mask, set_id, out_dir,
                amp_diag=r.get("raw_fit_amplitude"),
                resid_diag=r.get("raw_fit_residual"),
                used_threshold=residual_threshold,
            )
        results.append(r)

    for r in results:
        fname = out_dir / f"set{set_id}_{r['frequency_hz']/1e3:.2f}kHz.npz"
        np.savez_compressed(
            fname,
            amplitude_map_mean=r["amplitude_map_mean"],
            amplitude_map_std=r["amplitude_map_std"],
            phase_map_mean=r["phase_map_mean"],
            frequency_hz=r["frequency_hz"],
        )

    curve_df = build_resonance_curve(results)
    curve_df.to_csv(out_dir / f"set{set_id}_resonance_curve.csv", index=False)

    plot_resonance_curve(curve_df, set_id, out_dir)
    plot_mode_shape_grid(results, set_id, out_dir)
    plot_repeatability_grid(results, set_id, out_dir)

    print(f"Set {set_id} done -> {out_dir}")
    return curve_df


def main():
    parser = argparse.ArgumentParser(description="Process DHM Dataset 2")
    parser.add_argument("--root", type=Path, required=True,
                         help='Path to the "Dataset 2" root folder (contains '
                              'M1_bell, M2_Bell, "M3-M4 Bell", "M5 Bell")')
    parser.add_argument("--set", type=int, choices=[1, 2, 3, 4], default=None,
                         help="Process a single set only (omit to process all four)")
    parser.add_argument("--out", type=Path, default=Path("dhm_dataset2_processed"),
                         help="Output directory for maps, CSVs and plots")
    parser.add_argument("--residual-threshold", type=float, default=None,
                         help="Manual membrane-mask cutoff on fit residual. "
                              "Read this value off the histogram in "
                              "set<N>_mask_sanity_check.png (from a first run "
                              "with no threshold set) -- Otsu's automatic "
                              "choice has been shown unreliable on this data.")
    args = parser.parse_args()

    set_ids = [args.set] if args.set else [1, 2, 3, 4]
    for set_id in set_ids:
        run_set(args.root, set_id, args.out / f"set{set_id}",
                residual_threshold=args.residual_threshold)


if __name__ == "__main__":
    main()
