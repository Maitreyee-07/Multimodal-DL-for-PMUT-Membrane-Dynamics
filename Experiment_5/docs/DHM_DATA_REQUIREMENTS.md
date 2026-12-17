# DHM data requirements relative to the processed electrical data

## Bottom line

The requested model needs one complete, synchronized DHM acquisition for every independent electrical condition used as a supervised example. A condition is keyed by at least:

```text
device_id + session_id + mode_id + drive_frequency_hz + drive_voltage_v
```

Frames must never be paired independently. All phase positions and repetitions belonging to one condition form one target sequence and must remain in the same train, validation, or test split.

The current workspace is sufficient to exercise a **phase-only M1 baseline** after resolving a frequency-label conflict. It is not sufficient to train the specified five-mode phase+intensity latent-diffusion model.

## What the processed electrical files actually contain

| Electrical source | Conditions represented | Real measured columns | Appropriate model use | Limitation |
|---|---|---|---|---|
| Dataset 1, broad sweep | 10 V only, 100 kHz-3 MHz, 5 repeats | `frequency`, demodulator `x`, `y`, `r`, `phase`, uncertainty/power fields, auxiliaries and timestamps | Global resonance discovery, mode context, 10 V baseline | It cannot directly provide 1-9 V paired inputs |
| Dataset 2, local sweeps | Four resonance bands, 1-10 V, 3 repeats, 2,000 points/repeat | `frequency`, `x`, `y`, `r`, `phase`, `*stddev`, `*pwr`, auxiliary inputs, bandwidth/time-constant/timestamps | Primary condition input around a mode; estimate response at drive, peak shift, repeatability and apparent Q | It is a frequency sweep, not a raw `V(t)`/`I(t)` waveform |
| Dataset 3, fixed resonance | Five nominal modes, 1-10 V | `Time_s`, `Amplitude_V` | Optional stability/time-trace branch at the fixed resonant condition | Only one amplitude channel is saved; its physical node/calibration must be documented |

The core neural input should use one non-redundant electrical representation:

- Preferred from Dataset 2: normalized detuning plus `x` and `y` quadratures for each stored sweep repeat.
- Equivalent alternative: `log(r)` plus `sin(phase)` and `cos(phase)`.
- Do not feed `x`, `y`, `r`, raw phase, `amplitude_mV`, and `phase_deg` as if they were independent channels; several are exact transformations of the others.
- Use `xstddev`, `ystddev`, `rstddev`, and repeat-to-repeat variation as uncertainty/quality weights or auxiliary inputs.
- Treat bandwidth, time constant, settling flags, timestamps, and data-loss metadata as acquisition-quality/context fields.
- Treat `auxin0/1` as optional until their physical wiring is identified.

The available files do **not** contain direct terminal current `I(t)` or a raw applied voltage waveform `V(t)`. The model and paper should call them HF2LI demodulator/frequency-response data unless the instrument wiring and transfer function establish that a channel is calibrated current or admittance.

## Electrical-to-DHM pairing matrix

| Mode | Canonical DHM drive frequency | Processed local sweep | Fixed-resonance trace | DHM required per voltage |
|---|---:|---|---|---|
| M1 | 482.51 kHz | 460-500 kHz workbook | Resonant Freq 1 | Phase + intensity cycle at 482.51 kHz |
| M2 | 1.00652 MHz | 980-1050 kHz workbook | Resonant Freq 2 | Phase + intensity cycle at 1.00652 MHz |
| M3 | 1.8426 MHz, pending verification | 1800-1940 kHz workbook | Workbook filename says 1.8462 MHz | Phase + intensity cycle at the instrument-recorded frequency |
| M4 | 1.8817 MHz | 1800-1940 kHz workbook | Resonant Freq 4 | Phase + intensity cycle at 1.8817 MHz |
| M5 | 2.2827 MHz | 2280-2292 kHz workbook | Resonant Freq 5 | Phase + intensity cycle at 2.2827 MHz |

For voltage-varied Dataset 1, the required optical grid is `5 modes x 10 voltages = 50 acquisition conditions`. For frequency-varied Dataset 2, every selected optical frequency is a separate condition and must be matched to the same voltage and to the correct local electrical sweep. Interpolating an electrical sweep at an optical drive frequency is valid; inventing an optical target at an unmeasured frequency is not.

## DHM payload required for each condition

### 1. Primary dynamic targets - required

- Reconstructed wrapped phase maps for every recorded stroboscopic position and repetition.
- Reconstructed intensity maps for those same positions and repetitions if intensity prediction is part of the objective.
- Original file order and an explicit mapping from file to `phase_index`, `phase_angle_deg`, and `repetition_index`.
- Width, height, pixel pitch or field-of-view calibration, DHM wavelength, refractive medium/index, reflection/transmission geometry, and phase-to-height calibration.

Phase is the mechanical target. Intensity is primarily structural/optical context; its dynamic harmonic coefficients may be predicted, but static appearance should normally come from a reference image.

### 2. Stroboscopic timing and synchronization - required

- `strobo_timestamps.txt` or equivalent recorded phase-delay table.
- `strobosetup.xml` with samples per period, repetitions, drive/reference frequency, trigger source, phase offset and clock/reference configuration.
- HF2LI acquisition timestamps plus a stable acquisition/session identifier.
- Oscilloscope or instrument QC indicating that DHM reference and HF2LI drive were phase locked.

Uniform angles such as `2*pi*k/64` are only a fallback. The model should use the recorded phase positions because M2 frequency-sweep acquisitions may use 8 samples/period with 5 repetitions while other conditions use 64 x 3.

### 3. Static/reference optical data - strongly required

- No-actuation/reference phase map.
- No-actuation/reference intensity map.
- Reference acquisition timestamp and the same reconstruction settings as the dynamic sequence.

The reference intensity supplies membrane/electrode/focus/illumination structure. The reference phase supplies static topography. Targets should be dynamic changes relative to the reference or a clearly documented per-cycle baseline, rather than absolute optical appearance.

### 4. Registration and masks - required for reliable training

- Membrane mask, electrode mask if relevant, and valid-pixel/phase-quality mask.
- Rigid or similarity registration transform per acquisition.
- Common crop/ROI definition and output pixel grid.
- Focus, saturation, low-coherence and reconstruction-artifact flags.

Use intensity/reference images for translation, rotation, scale and crop checks. Avoid elastic registration because it can deform the physical mode shape.

### 5. Repetition and uncertainty data - required for weighting/QC

- Keep every original repetition, even after creating an averaged training target.
- Circular phase coherence or circular standard deviation per phase position/pixel.
- Intensity mean/std or robust dispersion per phase position/pixel.
- Endpoint closure error between 0 and 2*pi when a duplicated endpoint is stored.
- Phase-monitor timestamps and any phase-lock error measurement.

These quantities should become sample/pixel weights and evaluation metrics rather than being discarded.

### 6. Raw/reconstruction provenance - retain, optional as model input

- Holograms.
- `phbounds.txt`.
- Koala/reconstruction settings, software version and processing history.
- Optical exposure, gain, focus distance, objective/magnification and illumination settings.

Holograms are not needed for the first supervised model, but they are essential if phase/intensity reconstruction must later be repeated or audited.

## Interpretation of the 193 available phase files

Each current M1 voltage folder contains files `00000` through `00192`: 193 maps. The documented protocol says `64 samples x 3 repetitions = 192` samples. Data inspection shows strong circular similarity between frames separated by 64 and between frames 0 and 192, which is consistent with:

```text
rep 1: frames   0-63
rep 2: frames  64-127
rep 3: frames 128-191
frame 192: duplicated cycle endpoint / closure sample
```

The implementation handles this layout and excludes the duplicated endpoint from fitting while reporting its closure error. This remains an evidence-based inference because the timestamp/setup files that would prove the ordering are absent.

The third repetition also shows a nearly uniform optical phase offset relative to earlier repetitions. Spatial coherence remains high after accounting for that offset. This is why preprocessing estimates common-mode phase drift from the static border before circular averaging.

## Current workspace audit

Observed:

- 10 DHM acquisition conditions: M1 at 1-10 V.
- 193 phase maps per condition, 1,930 total.
- 800 x 800 little-endian float32 maps with a validated 23-byte header.
- Processed electrical local sweeps and fixed-resonance traces exist for all five documented modes and 1-10 V.

Missing from the available DHM subset:

- M2-M5 optical acquisitions (40 voltage-varied conditions).
- All intensity maps.
- All holograms.
- `strobo_timestamps.txt`, `phasemon_timestamps.txt`, `phbounds.txt`, and `strobosetup.xml`.
- No-actuation reference phase/intensity.
- Membrane/valid-pixel masks and registration transforms.
- Per-acquisition optical calibration/provenance.

Conflicts requiring source verification:

- Available DHM folder: `M1_841_52kHZ`; documented/matching electrical M1: 482.51 kHz.
- M3 DHM lecture: 1.8426 MHz; processed Dataset 3 filename: 1.8462 MHz.

## Minimum viable experiments

1. **Now:** phase-only M1 voltage baseline using processed Dataset 2 `x/y` sweeps and the ten available phase harmonic targets. Use leave-one-voltage-out or acquisition-level cross-validation. Treat results as feasibility only.
2. **After restoring complete phase data:** five-mode deterministic baseline with acquisition-level splits and held-out modes/frequencies.
3. **After restoring intensity/reference/metadata:** phase+intensity harmonic autoencoder.
4. **Only after deterministic baselines are credible:** conditional latent diffusion. With about 101 independent conditions, report uncertainty and compare against deterministic regression; diffusion cannot manufacture missing experimental coverage.

## Recommended canonical manifest fields

```text
condition_id, device_id, session_id, mode_id
drive_frequency_hz, drive_voltage_v, detuning_hz
electrical_sweep_path, electrical_repeat_ids, electrical_timestamp
dhm_phase_paths, dhm_intensity_paths, hologram_paths
phase_positions_rad, repetition_ids, duplicate_endpoint
reference_phase_path, reference_intensity_path
strobo_timestamp_path, phase_monitor_path, strobo_setup_path, phase_bounds_path
pixel_size_um, wavelength_nm, refractive_index, nm_per_rad
registration_transform, membrane_mask_path, valid_pixel_mask_path
focus_qc, phase_lock_qc, saturation_qc, notes
```

Every normalization-statistics file must state the training condition IDs from which it was computed. That prevents test-set leakage through global intensity/electrical statistics.
