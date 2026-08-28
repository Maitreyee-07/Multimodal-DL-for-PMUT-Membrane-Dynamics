"""
DHM Dataset 1 processing pipeline
==================================

Voltage-swept stroboscopic DHM dataset: 5 resonant modes (M1-M5), each held
at its own FIXED nominal resonant frequency, with drive VOLTAGE swept 1-10V.
This is the mirror image of Dataset 2 (which fixed voltage at 10V and swept
frequency). Turns raw phase .bin frames into, per voltage step:

    - unwrapped, masked, calibrated displacement stack  w(x, y, t)
    - per-pixel sinusoid fit -> amplitude map A(x, y) and mechanical phase map phi(x, y)
    - scalar summary (max/mean displacement, repeatability)

...and across each mode, a voltage-response curve plus mode-shape grids
across voltage for visual inspection.

CONFIRMED FROM DIAGNOSTICS (carried over from Dataset 2, re-verified where
noted -- see dhm_dataset2_pipeline.py for the full derivation history):
    - Files sit directly in <mode>/<mode>_<N>V/Bin/*.bin (NOT inside a zip)
      -- confirmed for M1_1V on real Dataset 1 data.
    - Header size computed per file as filesize - (800*800*4). Confirmed
      23 bytes on Dataset 1 data too (file size 2,560,023 bytes, identical
      to Dataset 2).
    - Each voltage folder has samples_per_period * repetitions + 1 files
      (64*3 + 1 = 193), confirmed identical file count to Dataset 2 on real
      M1_1V data. The +1 trailing frame is dropped, same reasoning as
      Dataset 2 (duplicate closing frame at phase-angle 0).
    - Mode folder names on disk: "M1", "M2", "M3", "M4", "M5" (confirmed via
      directory listing) -- simpler than Dataset 2's "M1_bell"/"M5 Bell"
      naming, no bell-specific suffix here.
    - Voltage folder naming: "<Mode>_<N>V", e.g. "M1_1V" .. "M1_10V"
      (confirmed via directory listing for M1; assumed the same convention
      holds for M2-M5 -- VERIFY this before running those modes for the
      first time, e.g. `ls ".../Dataset 1/M2"`).
    - No intensity data confirmed available (same as Dataset 2) -- membrane
      mask is built from a raw-wrapped-phase sinusoid fit, thresholded on
      fit RESIDUAL. IMPORTANT: on Dataset 2, automatic bimodal separation
      (both Otsu and a log-scale valley-finder) proved unreliable -- the
      background population sits as a subtle shoulder on the real-signal
      tail, not a cleanly separated peak. The same is likely true here.
      ALWAYS inspect set/mode's *_mask_sanity_check.png histogram yourself
      and pass --residual-threshold explicitly rather than trusting the
      Otsu default.
    - Nominal frequencies per mode (fixed, not swept, in this dataset):
      M1=482.51kHz, M2=1006.52kHz, M3=1.8426MHz, M4=1.8817MHz, M5=2.2827MHz.
    - MASK DIRECTION (fixed 2026-08-26 -- see below): membrane = LOW fit
      residual (clean single-sinusoid fit), background/frame/structure =
      HIGH fit residual (doesn't look like a clean periodic signal). This
      matches fit_sinusoid_stack's own docstring and
      build_membrane_mask_from_raw_fit's documented default of
      mask_high_residual=False. A previous version of this file called
      build_membrane_mask_from_raw_fit(..., mask_high_residual=True) from
      process_acquisition, which is backwards: it selected the HIGH-residual
      frame/anchor structure as "membrane" and discarded the true
      low-residual membrane interior. Confirmed from real output on this
      dataset:
        * M2: residual panel in M2_mask_sanity_check.png clearly shows the
          inner oval (true membrane) as low residual and the surrounding
          anchor/frame as high residual, but the old mask kept the frame and
          blacked out the oval.
        * M4: same pattern -- M4_mode_shape_grid.png showed both real
          membrane windows completely blank/NaN, with signal only along the
          thin high-residual central strut.
        * M3: with the inverted direction, the connected-component
          amplitude-floor filter in build_membrane_mask_from_raw_fit
          rejected every candidate blob (n=0 kept), giving an entirely empty
          mask -> all-NaN unwrap -> all-NaN scalar stats -> the empty M3 CSV
          and blank M3_mode_shape_grid.png observed.
      Fixed by defaulting mask_high_residual=False and exposing it as
      --mask-high-residual on the CLI (default off) instead of hardcoding
      True inside process_acquisition. RE-INSPECT every
      *_mask_sanity_check.png after re-running -- the manual
      --residual-threshold values chosen by eye against the old (inverted)
      masks may need to be re-read off the histograms.

STILL UNVERIFIED FOR DATASET 1 SPECIFICALLY (inherited from Dataset 2 but
not yet re-tested on this dataset's actual files):
    - Whether the temporal-unwrap-continuity fix holds at all 10 voltage
      steps. It was validated on Dataset 2 at samples_per_period=64 with
      peak displacement ~1170nm (~18.5 rad). Dataset 1's 10V condition for
      each mode is likely to be its highest-displacement point (same as
      Dataset 2's near-resonance points) -- inspect the repeatability grid
      especially carefully at 9V/10V for each mode.
    - Whether all 5 modes have EXACTLY 10 voltage folders with no gaps --
      the code warns if not, but hasn't been run against M2-M5 yet.

DESIGN NOTE -- shared mask across the whole voltage sweep (per mode):
    Dataset 2's README/processing notes call for a mask re-derived PER
    FREQUENCY POINT, because a fixed mask does not hold across a frequency
    sweep (established from the 465k/470k comparison there). Dataset 1 is
    different: frequency is HELD FIXED per mode and only drive VOLTAGE is
    swept, so the device geometry / optical alignment should not shift
    across voltage steps the way it can across a frequency sweep. This
    pipeline therefore intentionally derives ONE mask per mode (from the
    highest-voltage / best-SNR acquisition, see run_mode) and reuses it for
    every voltage step of that mode. This is a deliberate divergence from
    Dataset 2's per-point masking, not an oversight -- flag it if evidence
    ever emerges that alignment does drift across a voltage sweep.

USAGE
-----
    python dhm_dataset1_pipeline.py --root "/path/to/Dataset 1" --mode M1
    python dhm_dataset1_pipeline.py --root "/path/to/Dataset 1"   # all 5 modes

    # If a fresh mask sanity-check plot shows the mask is still inverted
    # (selecting frame/structure instead of membrane) for some future
    # dataset variant, override the direction explicitly:
    python dhm_dataset1_pipeline.py --root "..." --mode M1 --mask-high-residual

Quote --root if it contains spaces.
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

PIPELINE_VERSION = "dataset1-v2-maskfix-ampfloorfix-nreps"  # bump this string on every real code change

IMAGE_SHAPE = (800, 800)          # rows, cols
PHASE_DTYPE = np.float32
CALIBRATION_NM_PER_RAD = 63.17    # displacement_nm = phase_rad * CALIBRATION_NM_PER_RAD
EXPECTED_DATA_BYTES = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * 4  # float32

SAMPLES_PER_PERIOD = 64   # confirmed identical across Dataset 1 (unlike
REPETITIONS = 3           # Dataset 2's Set 2 anomaly of 8 samples/5 reps)
N_VOLTAGE_STEPS = 10      # 1V .. 10V, per the lecture notes' 5x10 matrix

MODE_DEFINITIONS = {
    "M1": dict(folder_name="M1", nominal_freq_hz=482.51e3),
    "M2": dict(folder_name="M2", nominal_freq_hz=1006.52e3),
    "M3": dict(folder_name="M3", nominal_freq_hz=1.8426e6),
    "M4": dict(folder_name="M4", nominal_freq_hz=1.8817e6),
    "M5": dict(folder_name="M5", nominal_freq_hz=2.2827e6),
}

# "M1_1V", "M1_10V" etc -- mode prefix, underscore, integer, "V".
VOLTAGE_FOLDER_REGEX = re.compile(r"^(?P<mode>M\d)_(?P<voltage>\d+)V$")


def parse_voltage_from_folder(folder_name: str) -> float:
    m = VOLTAGE_FOLDER_REGEX.match(folder_name.strip())
    if not m:
        raise ValueError(f"Could not parse voltage from folder name: {folder_name}")
    return float(m.group("voltage"))


# ----------------------------------------------------------------------------
# Indexing
# ----------------------------------------------------------------------------

@dataclass
class AcquisitionFolder:
    mode: str
    voltage: float
    nominal_freq_hz: float
    path: Path             # voltage-step folder, e.g. .../M1/M1_1V
    samples_per_period: int
    repetitions: int


def index_mode(root: Path, mode: str) -> list[AcquisitionFolder]:
    cfg = MODE_DEFINITIONS[mode]
    mode_dir = root / cfg["folder_name"]
    if not mode_dir.exists():
        raise FileNotFoundError(f"Expected mode directory not found: {mode_dir}")

    acquisitions = []
    for folder in sorted(p for p in mode_dir.iterdir() if p.is_dir()):
        try:
            voltage = parse_voltage_from_folder(folder.name)
        except ValueError:
            print(f"  [skip] could not parse voltage for {folder}")
            continue
        acquisitions.append(AcquisitionFolder(
            mode=mode, voltage=voltage, nominal_freq_hz=cfg["nominal_freq_hz"],
            path=folder, samples_per_period=SAMPLES_PER_PERIOD, repetitions=REPETITIONS,
        ))

    if len(acquisitions) != N_VOLTAGE_STEPS:
        print(f"  [warning] Mode {mode}: expected {N_VOLTAGE_STEPS} voltage "
              f"folders, found {len(acquisitions)}")
    return sorted(acquisitions, key=lambda a: a.voltage)


def list_frame_files(acq: AcquisitionFolder) -> list[Path]:
    """Ordered phase .bin files for one voltage step, truncated to exactly
    samples_per_period * repetitions (drops the trailing duplicate closing
    frame -- same pattern confirmed on Dataset 2 and on this dataset's
    M1_1V file count of 193 = 64*3 + 1)."""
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

def read_phase_bin(path: Path, shape: tuple[int, int] = IMAGE_SHAPE,
                    crop: tuple[slice, slice] | None = None) -> np.ndarray:
    """Read one phase frame, skipping a per-file computed header
    (filesize - width*height*4 bytes). Confirmed 23 bytes on real Dataset 1
    data (file size 2,560,023 bytes) but computed fresh each time rather
    than hardcoded, in case it ever varies.

    crop: optional (row_slice, col_slice) bounding box (see compute_bbox).
    If given, the frame is trimmed to that region immediately after
    reshaping -- the device only occupies a small fraction of the full
    800x800 sensor frame, so cropping here keeps every downstream array
    (masks, amplitude/phase/residual maps, plots) at the device's actual
    size instead of dragging along a big blank/background border."""
    raw = path.read_bytes()
    header_bytes = len(raw) - EXPECTED_DATA_BYTES
    if header_bytes < 0:
        raise ValueError(f"{path}: file smaller than expected image data "
                          f"({len(raw)} bytes, need >= {EXPECTED_DATA_BYTES})")
    data = np.frombuffer(raw, dtype=PHASE_DTYPE, offset=header_bytes).reshape(shape)
    if crop is not None:
        data = data[crop]
    return data.copy()


def compute_bbox(mask: np.ndarray, padding: int = 15) -> tuple[slice, slice]:
    """Bounding box of the True region of `mask`, padded outward by
    `padding` pixels (clipped to the array bounds) so the crop keeps a
    small margin around the device rather than cutting right at its edge.

    Used to trim every frame/map down to just the device's footprint --
    the raw 800x800 sensor frame is mostly empty background around a much
    smaller device, and carrying that background through unwrapping,
    sinusoid fitting, and every plot wastes time and makes the plots mostly
    blank. If `mask` has no True pixels at all, returns the full-frame
    bounding box unchanged (nothing to crop to)."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        print("  [warning] compute_bbox: mask is empty, cannot crop -- "
              "keeping full frame")
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    rmin = max(0, rmin - padding)
    rmax = min(mask.shape[0] - 1, rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(mask.shape[1] - 1, cmax + padding)
    return slice(rmin, rmax + 1), slice(cmin, cmax + 1)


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

    NOTE ON DIRECTION: this means a genuine membrane (a clean, coherent
    single-frequency vibration) should have LOW residual, and background /
    static structure (noisy, non-periodic, or non-sinusoidal signal) should
    have HIGH residual. See build_membrane_mask_from_raw_fit's
    mask_high_residual parameter, which defaults to False for exactly this
    reason -- do not flip that default without re-checking the sanity-check
    histogram against real data first.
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


def build_membrane_mask_from_raw_fit(raw_wrapped_stack, theta, dilate_iterations=8,
                                      residual_threshold=None,
                                      min_amplitude_rad=None,
                                      min_amplitude_percentile=None,
                                      apply_amplitude_floor=True,
                                      mask_high_residual=False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Locate the membrane WITHOUT spatially unwrapping the frame first.
    Spatial 2D unwrap_phase is unstable over large noisy/incoherent
    background regions (common outside the membrane) and can produce
    runaway artifacts with huge variance -- exactly the kind of thing that
    fools a naive "threshold the temporal variance" mask into picking a
    handful of artifact pixels instead of the real membrane (this exact
    failure mode was observed and fixed on Dataset 2 -- see that file's
    history for the full derivation).

    Instead: fit the cos/sin model directly to the RAW WRAPPED phase, and
    threshold on FIT RESIDUAL, not amplitude (amplitude was tried first on
    Dataset 2 and found to be backwards -- background noise can produce a
    LARGER apparent fit amplitude than genuine small-displacement membrane
    signal when sample count is low).

    Returns (mask, amplitude_map, residual_map, core_mask) -- inspect
    amplitude_map/residual_map if the mask still looks wrong; core_mask is
    the pre-dilation high-confidence region, safe for scalar peak-stat
    calculations (see comment above the dilation step for why the dilated
    `mask` itself is not).

    residual_threshold: if given, used directly instead of Otsu. STRONGLY
    RECOMMENDED to always supply this explicitly. On Dataset 2, automatic
    bimodal separation (Otsu, and a log-scale valley-finder that was tried
    and rejected) both proved unreliable -- the background population sits
    as a subtle shoulder on the tail of the real-signal population, not a
    cleanly separated peak. Inspect the residual histogram in
    <mode>_mask_sanity_check.png yourself, read off where the valley
    actually is, and pass that value in. Falls back to Otsu (with a loud
    warning) only if nothing is supplied.

    mask_high_residual: which side of the threshold counts as "membrane".
    Default False = membrane is the LOW-residual population (clean
    single-sinusoid fit), background/frame is HIGH-residual. This matches
    fit_sinusoid_stack's documented residual convention. Only flip this to
    True if a fresh mask sanity-check plot shows the opposite pattern on
    real data -- do not hardcode True at the call site without that check
    (a previous version of this pipeline did exactly that, which inverted
    the mask on M2/M4 and produced an empty mask on M3 -- see the
    module-level "MASK DIRECTION" note at the top of this file).

    apply_amplitude_floor / min_amplitude_rad / min_amplitude_percentile:
    IMPORTANT CAVEAT discovered on Dataset 1 M2 after the mask-direction fix
    (see module-level note): the amplitude floor below assumes the true
    membrane blob has ABOVE-median raw-fit amplitude, to distinguish it
    from a flat/static surface that also fits a sinusoid with near-zero
    residual. That assumption FAILS on this raw-wrapped-phase fit when a
    stiff anchor/frame structure happens to pick up more optical/vibration
    noise (and therefore more apparent raw-fit amplitude) than a genuinely
    small, clean membrane oscillation -- confirmed on M2, where the anchor
    region is visibly brighter than the true membrane oval in the
    raw-fit-amplitude diagnostic panel, so the default 60th-percentile
    floor discards the correct (low-residual, low-amplitude) membrane blob
    entirely, producing an empty mask.
    There is no single default that's safe across all 5 modes -- ALWAYS
    inspect the returned amp_diag/resid_diag (or the saved
    *_mask_sanity_check.png) after a change here:
      - min_amplitude_percentile: if given, use this percentile of
        amp[valid] as the floor instead of the hardcoded 60th. Try lowering
        it (e.g. 20-30) if the correct blob is being rejected.
      - min_amplitude_rad: if given, use this absolute floor instead of any
        percentile -- read it directly off the amp_diag colorbar range for
        the membrane blob in the sanity-check plot.
      - apply_amplitude_floor=False: skip the amplitude floor entirely and
        keep every low-residual blob above the size_frac_threshold. Safe to
        try first when a mode comes out with an empty mask -- if a single
        large low-residual blob is already dominant, the floor was very
        likely the reason it got dropped, and size filtering alone may be
        enough.
    """
    amp, _phase, resid = fit_sinusoid_stack(raw_wrapped_stack, theta)

    valid = ~np.isnan(resid)
    if residual_threshold is not None:
        thresh = residual_threshold
    else:
        thresh = threshold_otsu(resid[valid])
        print(f"  [warning] no manual residual_threshold given -- using Otsu "
              f"({thresh:.3f}), which was shown unreliable on this kind of "
              f"unbalanced histogram for Dataset 2. Inspect the residual "
              f"histogram in the mask sanity-check plot and pass an "
              f"explicit --residual-threshold.")
    if mask_high_residual:
        candidate = valid & (resid > thresh)
    else:
        candidate = valid & (resid < thresh)
    candidate = ndimage.binary_closing(candidate, iterations=3)
    candidate = ndimage.binary_opening(candidate, iterations=3)
    labeled, n = ndimage.label(candidate)
    if n == 0:
        print("  [warning] no candidate membrane region found from residual "
              "thresholding -- inspect residual_map manually")
        return candidate, amp, resid, candidate
    if n > 1:
        sizes = ndimage.sum(candidate, labeled, range(1, n + 1))
        mean_amps = ndimage.mean(amp, labeled, range(1, n + 1))
        size_frac_threshold = 0.15
        size_keep = [i + 1 for i, s in enumerate(sizes)
                     if s >= size_frac_threshold * sizes.max()]
        if apply_amplitude_floor:
            # a static/flat surface fits a sinusoid with ~zero residual too,
            # so size alone can't tell it apart from real membrane motion --
            # require a minimum mean fitted amplitude as well. See the
            # apply_amplitude_floor/min_amplitude_rad/min_amplitude_percentile
            # docstring above for why this floor is NOT safe to trust blindly
            # -- it assumes the membrane is the higher-amplitude blob, which
            # does not always hold on a raw-wrapped-phase fit.
            if min_amplitude_rad is not None:
                amp_floor = min_amplitude_rad
            else:
                pct = min_amplitude_percentile if min_amplitude_percentile is not None else 60
                amp_floor = np.nanpercentile(amp[valid], pct)
            keep_labels = [i + 1 for i, (s, a) in enumerate(zip(sizes, mean_amps))
                           if s >= size_frac_threshold * sizes.max() and a > amp_floor]
            if not keep_labels and size_keep:
                print("  [warning] amplitude floor rejected every "
                      f"size-qualifying region (floor={amp_floor:.3f} rad) "
                      "-- resulting mask is empty even though "
                      f"{len(size_keep)} region(s) passed the size filter. "
                      "This usually means the membrane is the LOWER-amplitude "
                      "blob on this fit (seen on Dataset 1 M2) -- try "
                      "apply_amplitude_floor=False or a lower "
                      "min_amplitude_percentile/min_amplitude_rad.")
        else:
            keep_labels = size_keep
        candidate = np.isin(labeled, keep_labels)
        if not keep_labels:
            print("  [warning] connected-component filter rejected every "
                  "candidate region -- resulting mask is empty. If "
                  "mask_high_residual/residual_threshold were just changed, "
                  "re-inspect the sanity-check histogram.")

    # Dilate: amplitude (and thus fit quality) fades toward the membrane
    # edge and to ~0 at any nodal line, so the low-residual core alone will
    # under-cover the true membrane extent. Grow outward before this gets
    # used as the boundary for spatial unwrapping.
    #
    # IMPORTANT: this dilated margin is appropriate for the SPATIAL maps
    # (amplitude_map, phase_map) and for unwrapping, but is NOT safe to use
    # for SCALAR summary stats like max/peak displacement. Confirmed on
    # synthetic test data: the margin can pull in a large ring of pure
    # background noise (up to ~9% of total mask pixels in the tested case)
    # when the true membrane has a hard edge -- large enough to dominate
    # even a 99.5th-percentile statistic and produce a scalar peak that's
    # flat/noise-floor-level regardless of the real signal. The pre-dilation
    # `candidate` mask is returned separately so callers can compute scalar
    # stats from the high-confidence core only.
    core_mask = candidate.copy()
    mask = ndimage.binary_dilation(candidate, iterations=dilate_iterations)
    return mask, amp, resid, core_mask


def unwrap_within_mask(raw_phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Spatially unwrap only inside `mask`.

    IMPORTANT: real device masks are often multiply-connected (e.g. a
    frame/bridge structure with open window holes, not a solid disc).
    unwrap_phase on a masked array over a domain WITH HOLES is extremely
    slow / can effectively hang (measured on Dataset 2: 0.07s for a solid
    disc mask vs. still not finished after 90s for a holey mask of the same
    size) and is exactly what produced seam/notch artifacts near resonance,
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
    differ from its neighbors). Confirmed necessary on Dataset 2 -- without
    this, per-pixel amplitude recovery can flip sign relative to ground
    truth. Valid as long as the true physical change between consecutive
    frames stays under pi radians -- holds at samples_per_period=64 even at
    the largest displacements seen on Dataset 2 (~1170nm peak, ~1.8 rad
    worst-case inter-frame step). NaN (outside-mask) pixels pass through
    unaffected."""
    n, h, w = unwrapped_stack.shape
    flat = unwrapped_stack.reshape(n, h * w)
    valid_cols = ~np.isnan(flat).any(axis=0)
    out = flat.copy()
    if valid_cols.any():
        out[:, valid_cols] = np.unwrap(flat[:, valid_cols], axis=0)
    return out.reshape(n, h, w)


def _rep_is_corrupted(raw_wrapped_stack: np.ndarray, mask: np.ndarray,
                       frac_threshold: float = 0.005,
                       step_threshold: float = 0.9 * np.pi) -> tuple[bool, float]:
    """Flags a repetition whose raw wrapped-phase frame-to-frame steps (inside
    `mask`) violate the <pi assumption `_unwrap_temporal` depends on. Confirmed
    necessary on Dataset 1 M1 at 8-10V -- some reps show >1% of masked pixels
    stepping past 0.9*pi between frames, corrupting that rep's unwrap while
    sibling reps stay clean (see diagnose_unwrap_9v10v.py). Returns
    (is_corrupted, frac_over_threshold) so callers can log the actual number."""
    diffs = np.diff(raw_wrapped_stack, axis=0)
    diffs_wrapped = (diffs + np.pi) % (2 * np.pi) - np.pi
    in_mask = diffs_wrapped[:, mask]
    frac_over = np.mean(np.abs(in_mask) > step_threshold)
    return frac_over > frac_threshold, float(frac_over)


# ----------------------------------------------------------------------------
# Per-acquisition-folder processing
# ----------------------------------------------------------------------------

def process_acquisition(acq: AcquisitionFolder, mask: np.ndarray | None,
                         core_mask: np.ndarray | None = None,
                         residual_threshold: float | None = None,
                         crop: tuple[slice, slice] | None = None,
                         mask_padding: int = 15,
                         mask_high_residual: bool = False,
                         min_amplitude_rad: float | None = None,
                         min_amplitude_percentile: float | None = None,
                         apply_amplitude_floor: bool = True) -> dict:
    """Process one voltage step across all repetitions.

    Order matters: the membrane mask is found from the RAW WRAPPED phase
    (via a per-pixel sinusoid fit), BEFORE any spatial unwrapping happens.
    Only after the mask is known do we spatially unwrap, and only within
    (a dilated version of) that masked region.

    If mask is None, both mask and core_mask are derived fresh from this
    acquisition's first repetition, AND a bounding box is computed around
    that mask (see compute_bbox) and used to crop the mask, core_mask, the
    diagnostic maps, and the frames already read for this call -- so the
    "not-yet-cropped" first call still benefits from cropping for its own
    downstream unwrap/fit work. The chosen bbox is returned as
    `crop_bbox` in the result dict so callers can reuse it (see `crop`
    below) for every other acquisition in the same mode.

    If `crop` is given (a bounding box from a previous call), frames are
    read pre-cropped straight away -- there's no need to read/hold the
    full 800x800 frame at all once the device's footprint is known.

    Otherwise the given mask/core_mask are reused across a mode (faster,
    keeps ROI consistent) -- fine as long as alignment doesn't drift
    between voltage steps (see module-level DESIGN NOTE on why this is
    expected to hold for a fixed-frequency voltage sweep).

    core_mask (pre-dilation, high-confidence membrane) is used for scalar
    peak-displacement stats; the dilated `mask` is used for the spatial
    maps and unwrapping. See build_membrane_mask_from_raw_fit for why these
    need to be different -- the dilation margin can pull in enough
    background noise to dominate even a robust percentile statistic.

    mask_high_residual: forwarded to build_membrane_mask_from_raw_fit when
    `mask is None` (i.e. only matters on the call that derives the mask).
    Defaults to False (membrane = low residual) -- see the module-level
    "MASK DIRECTION" note for why this must not be hardcoded to True.

    Each repetition's raw wrapped-phase frame-to-frame steps are checked via
    _rep_is_corrupted before unwrapping -- reps that violate the <pi
    inter-frame-step assumption behind _unwrap_temporal are dropped rather
    than averaged in. Confirmed necessary on Dataset 1 M1 at 8-10V, where
    individual reps (not whole voltage steps) showed >1% of masked pixels
    stepping past 0.9*pi while sibling reps stayed clean (see
    diagnose_unwrap_9v10v.py). If every rep gets flagged, falls back to
    using all reps unfiltered rather than returning nothing. The number of
    reps actually used (and which were dropped) is recorded in the
    returned dict as `n_reps_used` / `dropped_rep_indices`, so a
    std == 0.0 in the summary CSV (only one rep survived) is distinguishable
    from genuine perfect repeatability.
    """
    files = list_frame_files(acq)
    n_frames = acq.samples_per_period
    n_reps = acq.repetitions
    theta = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)

    raw_reps_wrapped = []
    for r in range(n_reps):
        rep_files = files[r * n_frames:(r + 1) * n_frames]
        raw_reps_wrapped.append(np.stack([read_phase_bin(f, crop=crop) for f in rep_files]))

    diagnostics = {}
    bbox = crop
    if mask is None:
        full_mask, amp_diag, resid_diag, full_core_mask = build_membrane_mask_from_raw_fit(
            raw_reps_wrapped[0], theta, residual_threshold=residual_threshold,
            mask_high_residual=mask_high_residual,
            min_amplitude_rad=min_amplitude_rad,
            min_amplitude_percentile=min_amplitude_percentile,
            apply_amplitude_floor=apply_amplitude_floor)
        # `crop` was None to get here, so raw_reps_wrapped is still
        # full-frame -- compute the device's bounding box now and crop
        # everything (mask, core_mask, diagnostics, and the frames already
        # in memory) down to it before continuing.
        bbox = compute_bbox(full_mask, padding=mask_padding)
        print(f"  [info] {acq.mode}: cropped ROI to rows "
              f"{bbox[0].start}:{bbox[0].stop}, cols {bbox[1].start}:{bbox[1].stop} "
              f"(full frame was {IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]})")
        mask = full_mask[bbox]
        core_mask = full_core_mask[bbox]
        diagnostics = dict(raw_fit_amplitude=amp_diag[bbox], raw_fit_residual=resid_diag[bbox])
        raw_reps_wrapped = [stack[:, bbox[0], bbox[1]] for stack in raw_reps_wrapped]

    if not mask.any():
        print(f"  [warning] {acq.mode} {acq.voltage:.0f}V: membrane mask is "
              f"completely empty -- all downstream stats for this "
              f"acquisition will be NaN. Check --residual-threshold and "
              f"--mask-high-residual against the mask sanity-check plot.")

    def _process_rep(raw_wrapped_stack):
        unwrapped_stack = np.stack([
            unwrap_within_mask(frame, mask) for frame in raw_wrapped_stack
        ])
        unwrapped_stack = _unwrap_temporal(unwrapped_stack)

        masked_stack = unwrapped_stack - np.nanmedian(unwrapped_stack[:, mask])
        displacement_stack_nm = masked_stack * CALIBRATION_NM_PER_RAD

        amp_map, phase_map, _resid = fit_sinusoid_stack(displacement_stack_nm, theta, mask=mask)
        # Restricted to core_mask (pre-dilation) -- see docstring above and
        # build_membrane_mask_from_raw_fit for why the dilated margin isn't
        # safe for scalar stats. Confirmed on synthetic test: without this,
        # max/percentile displacement came out flat regardless of true
        # voltage, dominated by background noise in the dilation ring.
        core_amp = np.where(core_mask, amp_map, np.nan)
        max_disp = np.nanpercentile(core_amp, 99.5)
        mean_disp = np.nanmean(core_amp)
        return amp_map, phase_map, max_disp, mean_disp

    rep_amplitudes, rep_phases, rep_max_disp, rep_mean_disp = [], [], [], []
    dropped_rep_indices = []
    for rep_idx, raw_wrapped_stack in enumerate(raw_reps_wrapped):
        is_bad, frac_over = _rep_is_corrupted(raw_wrapped_stack, mask)
        if is_bad:
            print(f"  [warning] {acq.mode} {acq.voltage:.0f}V rep {rep_idx}: "
                  f"{frac_over:.4%} of masked pixels exceed 0.9*pi inter-frame "
                  f"step -- dropping this rep (temporal unwrap unreliable)")
            dropped_rep_indices.append(rep_idx)
            continue
        amp_map, phase_map, max_disp, mean_disp = _process_rep(raw_wrapped_stack)
        rep_amplitudes.append(amp_map)
        rep_phases.append(phase_map)
        rep_max_disp.append(max_disp)
        rep_mean_disp.append(mean_disp)

    fell_back_all_reps = False
    if not rep_amplitudes:
        print(f"  [warning] {acq.mode} {acq.voltage:.0f}V: ALL reps flagged "
              f"corrupted -- falling back to keeping all reps unfiltered")
        fell_back_all_reps = True
        dropped_rep_indices = []
        for raw_wrapped_stack in raw_reps_wrapped:
            amp_map, phase_map, max_disp, mean_disp = _process_rep(raw_wrapped_stack)
            rep_amplitudes.append(amp_map)
            rep_phases.append(phase_map)
            rep_max_disp.append(max_disp)
            rep_mean_disp.append(mean_disp)

    amp_stack = np.stack(rep_amplitudes)
    phase_stack = np.stack(rep_phases)
    n_reps_used = len(rep_amplitudes)

    if n_reps_used == 1:
        print(f"  [info] {acq.mode} {acq.voltage:.0f}V: only 1 rep "
              f"contributed to this result (std will read as 0.0 -- that's "
              f"an artifact of a single surviving rep, not measured "
              f"repeatability).")

    return dict(
        mode=acq.mode,
        voltage=acq.voltage,
        nominal_freq_hz=acq.nominal_freq_hz,
        amplitude_map_mean=np.nanmean(amp_stack, axis=0),
        amplitude_map_std=np.nanstd(amp_stack, axis=0),
        phase_map_mean=np.nanmean(phase_stack, axis=0),
        # NOTE: max_displacement_nm is the 99.5th percentile, not the true
        # max -- see comment above rep_max_disp.append() for why.
        max_displacement_nm=float(np.mean(rep_max_disp)),
        max_displacement_nm_std=float(np.std(rep_max_disp)),
        mean_displacement_nm=float(np.mean(rep_mean_disp)),
        mask=mask,
        core_mask=core_mask,
        crop_bbox=bbox,
        n_reps_used=n_reps_used,
        n_reps_total=n_reps,
        dropped_rep_indices=dropped_rep_indices,
        fell_back_all_reps=fell_back_all_reps,
        **diagnostics,
    )


# ----------------------------------------------------------------------------
# Mode-level analysis
# ----------------------------------------------------------------------------

def build_voltage_response_curve(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([
        dict(voltage=r["voltage"],
             max_displacement_nm=r["max_displacement_nm"],
             max_displacement_nm_std=r["max_displacement_nm_std"],
             mean_displacement_nm=r["mean_displacement_nm"],
             n_reps_used=r["n_reps_used"],
             n_reps_total=r["n_reps_total"],
             dropped_rep_indices=",".join(str(i) for i in r["dropped_rep_indices"]),
             fell_back_all_reps=r["fell_back_all_reps"])
        for r in results
    ]).sort_values("voltage").reset_index(drop=True)
    return df


def plot_voltage_response_curve(df: pd.DataFrame, mode: str, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(df.voltage, df.max_displacement_nm,
                yerr=df.max_displacement_nm_std, marker="o", capsize=3)
    # Flag points where std==0.0 only because a single rep survived, so
    # this isn't misread as measured perfect repeatability.
    single_rep = df.n_reps_used <= 1
    if single_rep.any():
        ax.scatter(df.voltage[single_rep], df.max_displacement_nm[single_rep],
                    facecolors="none", edgecolors="red", s=120, linewidths=1.5,
                    label="only 1 rep used (std not meaningful)")
        ax.legend(fontsize=8)
    ax.set_xlabel("Drive voltage (V)")
    ax.set_ylabel("Max displacement amplitude (nm)")
    ax.set_title(f"{mode}: displacement vs. drive voltage")
    fig.tight_layout()
    fig.savefig(out_dir / f"{mode}_voltage_response_curve.png", dpi=150)
    plt.close(fig)


def plot_mode_shape_grid(results: list[dict], mode: str, out_dir: Path) -> None:
    """IMPORTANT: uses a SHARED color scale (vmin=0, vmax=global max) across
    every panel -- per-panel auto-scaling makes small low-voltage signals
    visually indistinguishable from large high-voltage ones, actively
    misleading when comparing across voltage (this exact issue was caught
    and fixed on Dataset 2's frequency-axis version of this plot)."""
    results = sorted(results, key=lambda r: r["voltage"])
    n = len(results)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))

    global_vmax = np.nanmax([np.nanmax(r["amplitude_map_mean"]) for r in results])
    if not np.isfinite(global_vmax):
        print(f"  [warning] {mode}: amplitude_map_mean is all-NaN across "
              f"every voltage step -- mode-shape grid will be blank. This "
              f"means the membrane mask was empty for this mode; check "
              f"--residual-threshold / --mask-high-residual against "
              f"{mode}_mask_sanity_check.png before trusting any other "
              f"output for this mode.")
        global_vmax = 1.0

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, r in zip(axes, results):
        im = ax.imshow(r["amplitude_map_mean"], cmap="inferno", vmin=0, vmax=global_vmax)
        ax.set_title(f"{r['voltage']:.0f} V", fontsize=9)
        ax.axis("off")
    for ax in axes[len(results):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02,
                      label="displacement amplitude (nm)")
    fig.suptitle(f"{mode}: amplitude-map evolution across voltage "
                 f"(shared color scale, 0-{global_vmax:.0f} nm)")
    fig.savefig(out_dir / f"{mode}_mode_shape_grid.png", dpi=150)
    plt.close(fig)


def plot_repeatability_grid(results: list[dict], mode: str, out_dir: Path) -> None:
    """Plots amplitude_map_std (spread ACROSS REPETITIONS) with a shared
    scale. Key diagnostic for real-vs-artifact signal: a genuine repeatable
    mechanical effect gives LOW std, a leftover unwrap/fit issue tends to
    vary rep-to-rep and shows HIGH std. Pay special attention to the
    highest voltages (8-10V) here -- that's the largest-displacement
    condition and the closest analog to Dataset 2's near-resonance points,
    which is where the temporal-unwrap-continuity fix was needed most.

    Panels for voltage steps where only 1 rep survived (see n_reps_used)
    are annotated -- their std is trivially 0.0 and not a repeatability
    measurement."""
    results = sorted(results, key=lambda r: r["voltage"])
    n = len(results)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))

    global_vmax = np.nanmax([np.nanmax(r["amplitude_map_std"]) for r in results])
    if not np.isfinite(global_vmax):
        global_vmax = 1.0

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    im = None
    for ax, r in zip(axes, results):
        im = ax.imshow(r["amplitude_map_std"], cmap="inferno", vmin=0, vmax=global_vmax)
        title = f"{r['voltage']:.0f} V"
        if r["n_reps_used"] <= 1:
            title += "\n(1 rep only)"
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes[len(results):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02,
                      label="amplitude std across repetitions (nm)")
    fig.suptitle(f"{mode}: rep-to-rep repeatability (shared color scale, "
                 f"0-{global_vmax:.0f} nm) -- high std = suspect artifact, not signal")
    fig.savefig(out_dir / f"{mode}_repeatability_grid.png", dpi=150)
    plt.close(fig)


def plot_mask_sanity_check(mask: np.ndarray, mode: str, out_dir: Path,
                            amp_diag: np.ndarray | None = None,
                            resid_diag: np.ndarray | None = None,
                            used_threshold: float | None = None,
                            mask_high_residual: bool = False) -> None:
    """Always inspect this before trusting anything downstream.

    The residual HISTOGRAM panel is the most important one for answering
    "is the mask excluding real membrane signal, or genuine background?"
    Automatic bimodal separation (Otsu, and a log-scale valley-finder) were
    both tested on Dataset 2 and found unreliable -- the background
    population sits as a subtle shoulder on the real-signal population's
    tail, not a cleanly separated peak. READ THE VALLEY LOCATION YOURSELF
    from this histogram and pass it via --residual-threshold if the
    default (Otsu, shown for reference) looks wrong.

    Also cross-check the "membrane mask" panel against "raw-fit residual
    (pre-mask)": the mask should cover the LOW-residual (dark, in the
    magma colormap used here) region if mask_high_residual=False, or the
    HIGH-residual (bright) region if True. If the mask panel looks like it
    covers the wrong side of that image, --mask-high-residual is set
    wrong."""
    n_panels = 1 + (amp_diag is not None) + (resid_diag is not None) * 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    axes = np.atleast_1d(axes)

    axes[0].imshow(mask, cmap="gray")
    direction_label = "high" if mask_high_residual else "low"
    axes[0].set_title(f"{mode}: membrane mask\n(keeping {direction_label}-residual pixels)")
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
        axes[i].set_title("raw-fit residual (pre-mask)\nmembrane should be the "
                           f"{direction_label}-residual (" +
                           ("bright" if mask_high_residual else "dark") + ") region")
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
                           "pass it as --residual-threshold if Otsu looks wrong")
        axes[i].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / f"{mode}_mask_sanity_check.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def run_mode(root: Path, mode: str, out_dir: Path,
             residual_threshold: float | None = None,
             mask_padding: int = 15,
             mask_high_residual: bool = False,
             min_amplitude_rad: float | None = None,
             min_amplitude_percentile: float | None = None,
             apply_amplitude_floor: bool = True) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    acquisitions = index_mode(root, mode)  # ascending by voltage

    # Build the reference mask from the HIGHEST-voltage acquisition, not the
    # first one processed. Dataset 1 starts its sweep at 1V (weakest, noisiest
    # signal), so building the mask from acquisitions[0] locks in a
    # residual-threshold cut made on the worst-SNR frame -- it only manages to
    # separate signal from background wherever local SNR happens to be
    # marginally better (e.g. one window of a two-window device), and that
    # incomplete mask then gets reused, unchanged, across the whole sweep.
    # The highest-voltage acquisition has the best SNR and is the most
    # representative frame to derive the true membrane extent from.
    #
    # This mask is then reused, UNCHANGED, across every voltage step of this
    # mode -- see the module-level DESIGN NOTE for why that's appropriate
    # for a fixed-frequency voltage sweep (unlike Dataset 2's frequency
    # sweep, where a fixed mask does not hold).
    mask_acq = acquisitions[-1]
    print(f"Building membrane mask from {mode}, {mask_acq.voltage:.0f} V "
          f"(highest voltage = best SNR reference)...")
    mask_result = process_acquisition(mask_acq, mask=None, core_mask=None,
                                       residual_threshold=residual_threshold,
                                       mask_padding=mask_padding,
                                       mask_high_residual=mask_high_residual,
                                       min_amplitude_rad=min_amplitude_rad,
                                       min_amplitude_percentile=min_amplitude_percentile,
                                       apply_amplitude_floor=apply_amplitude_floor)
    shared_mask = mask_result["mask"]
    shared_core_mask = mask_result["core_mask"]
    # The bounding box computed while building the mask -- reused below so
    # every other voltage step in this mode reads pre-cropped frames too
    # (same ROI, so masks/maps/plots all stay aligned and small).
    shared_crop = mask_result["crop_bbox"]
    plot_mask_sanity_check(
        shared_mask, mode, out_dir,
        amp_diag=mask_result.get("raw_fit_amplitude"),
        resid_diag=mask_result.get("raw_fit_residual"),
        used_threshold=residual_threshold,
        mask_high_residual=mask_high_residual,
    )

    results = []
    for acq in acquisitions:
        if acq is mask_acq:
            # Already processed above -- don't redo the work, just reuse it.
            results.append(mask_result)
            continue
        print(f"Processing {mode}, {acq.voltage:.0f} V ...")
        r = process_acquisition(acq, mask=shared_mask, core_mask=shared_core_mask,
                                 residual_threshold=residual_threshold,
                                 crop=shared_crop)
        results.append(r)

    # Restore ascending-voltage order for everything downstream (saving,
    # curve building, plotting all assume/prefer voltage-sorted results).
    results.sort(key=lambda r: r["voltage"])

    for r in results:
        fname = out_dir / f"{mode}_{r['voltage']:.0f}V.npz"
        np.savez_compressed(
            fname,
            amplitude_map_mean=r["amplitude_map_mean"],
            amplitude_map_std=r["amplitude_map_std"],
            phase_map_mean=r["phase_map_mean"],
            voltage=r["voltage"],
            nominal_freq_hz=r["nominal_freq_hz"],
            n_reps_used=r["n_reps_used"],
            n_reps_total=r["n_reps_total"],
        )

    curve_df = build_voltage_response_curve(results)
    curve_df.to_csv(out_dir / f"{mode}_voltage_response_curve.csv", index=False)

    plot_voltage_response_curve(curve_df, mode, out_dir)
    plot_mode_shape_grid(results, mode, out_dir)
    plot_repeatability_grid(results, mode, out_dir)

    print(f"{mode} done -> {out_dir}")
    return curve_df


def main():
    parser = argparse.ArgumentParser(description="Process DHM Dataset 1")
    parser.add_argument("--root", type=Path, required=True,
                         help='Path to the "Dataset 1" root folder (contains '
                              'M1, M2, M3, M4, M5)')
    parser.add_argument("--mode", type=str, choices=list(MODE_DEFINITIONS), default=None,
                         help="Process a single mode only (omit to process all five)")
    parser.add_argument("--out", type=Path, default=Path("dhm_dataset1_processed"),
                         help="Output directory for maps, CSVs and plots")
    parser.add_argument("--residual-threshold", type=float, default=None,
                         help="Manual membrane-mask cutoff on fit residual. "
                              "Run once with no threshold first, read the "
                              "valley off <mode>_mask_sanity_check.png's "
                              "histogram, then re-run with this set -- Otsu's "
                              "automatic choice was shown unreliable on "
                              "Dataset 2's version of this same histogram.")
    parser.add_argument("--mask-padding", type=int, default=15,
                         help="Pixels of margin kept around the device's "
                              "bounding box when cropping every frame/map "
                              "down to its footprint (default: 15). Increase "
                              "this if the mode-shape or repeatability grids "
                              "look like they're clipping into the device.")
    parser.add_argument("--mask-high-residual", action="store_true", default=False,
                         help="Treat the HIGH-fit-residual population as the "
                              "membrane instead of the LOW-residual one. "
                              "Default is off (membrane = low residual), "
                              "which matches fit_sinusoid_stack's documented "
                              "convention. Only set this if a fresh "
                              "<mode>_mask_sanity_check.png shows the "
                              "membrane sitting on the high-residual side "
                              "for your data -- do not set it blindly.")
    parser.add_argument("--no-amplitude-floor", dest="apply_amplitude_floor",
                         action="store_false", default=True,
                         help="Skip the connected-component amplitude floor "
                              "entirely (keep any low/high-residual blob "
                              "that passes the size filter alone). Try this "
                              "first if a mode's mask sanity-check shows an "
                              "empty mask despite a clean-looking residual "
                              "histogram -- confirmed necessary on Dataset 1 "
                              "M2, where the anchor structure has HIGHER "
                              "raw-fit amplitude than the true (low-"
                              "amplitude) membrane, so the default floor "
                              "discards the correct region.")
    parser.add_argument("--min-amplitude-percentile", type=float, default=None,
                         help="Percentile (0-100) of raw-fit amplitude used "
                              "as the connected-component floor, instead of "
                              "the hardcoded default of 60. Lower this if "
                              "the correct membrane blob is being rejected "
                              "for having below-median amplitude.")
    parser.add_argument("--min-amplitude-rad", type=float, default=None,
                         help="Absolute raw-fit-amplitude floor (radians) "
                              "for the connected-component filter, read off "
                              "the amp_diag colorbar in the sanity-check "
                              "plot. Overrides --min-amplitude-percentile "
                              "if both are given.")
    args = parser.parse_args()

    print(f"[pipeline version: {PIPELINE_VERSION}]")
    modes = [args.mode] if args.mode else list(MODE_DEFINITIONS)
    for mode in modes:
        run_mode(args.root, mode, args.out / mode,
                  residual_threshold=args.residual_threshold,
                  mask_padding=args.mask_padding,
                  mask_high_residual=args.mask_high_residual,
                  min_amplitude_rad=args.min_amplitude_rad,
                  min_amplitude_percentile=args.min_amplitude_percentile,
                  apply_amplitude_floor=args.apply_amplitude_floor)


if __name__ == "__main__":
    main()