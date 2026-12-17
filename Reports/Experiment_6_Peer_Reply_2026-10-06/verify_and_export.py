"""Export provenance and diagnostics for the peer reply; preserve existing artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "Experiment_6/Data/phase_only_registered_v1"
RUN = ROOT / "Experiment_6/Output/all_modes_full_seed29"
sys.path.insert(0, str(ROOT / "Experiment_5"))
sys.path.insert(0, str(ROOT / "Experiment_6"))
from pmut_dhm.preprocessing import prepare_phase_acquisition
from pmut_dhm.registration import register_prepared_maps, _registration_signature
from virtual_microscope.metrics import circular_rmse, circular_r2_score, render_harmonics

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = read_json(DATA / "experiment6_manifest.json")
qc = {x["condition_id"]: x for x in read_json(DATA / "quality_control.json")}
provenance = read_json(RUN / "provenance.json")
metrics = read_json(RUN / "metrics.json")
config = read_json(ROOT / "Experiment_5/config/dataset.json")
folders = {
    "M1": "M1_481_52kHZ", "M2": "M2_1006520_Hz", "M3": "M3_1842600_Hz",
    "M4": "M4_1881700_Hz", "M5": "M5_2282700_Hz",
}
rows = []
current_paths = {}
for acquisition in manifest["acquisitions"]:
    cid = acquisition["condition_id"]
    mode = acquisition["mode"]
    voltage = acquisition["voltage_v"]
    q = qc[cid]
    dirname = cid if mode == "M1" else f"{voltage:g}V"
    current = ROOT / "Dataset/DHM/Dataset 1" / folders[mode] / dirname / "Bin"
    phase_directories = {p.parent for p in current.rglob("*_phase.bin")}
    if len(phase_directories) != 1:
        raise ValueError(f"Expected exactly one phase-map directory for {cid}: {phase_directories}")
    current = phase_directories.pop()
    current_paths[cid] = current
    row = {k: acquisition[k] for k in (
        "condition_id", "mode", "device_id", "session_id", "voltage_v", "voltage_convention",
    )}
    row.update({
        "identity_status": "configured labels; physical device/session identity not independently verified",
        "configured_drive_frequency_hz": acquisition["drive_frequency_hz"],
        "verified_actual_drive_frequency_hz": "",
        "frequency_provenance": acquisition["frequency_provenance"],
        "recorded_dhm_bin_directory": q["dhm"]["source_directory"],
        "recorded_directory_exists": Path(q["dhm"]["source_directory"]).exists(),
        "current_candidate_dhm_bin_directory": str(current.relative_to(ROOT)),
        "current_directory_exists": current.exists(),
        "current_phase_file_count": len(list(current.glob("*_phase.bin"))),
        "current_path_identity_status": "located by mode and voltage; see verification.json for rebuilt examples",
        "electrical_sweep_workbook": config["modes"][mode]["sweep_workbook"],
        "electrical_fixed_workbook": config["modes"][mode]["fixed_workbook"],
        "prepared_phase_path": str((DATA / acquisition["phase_path"]).relative_to(ROOT)),
        "prepared_electrical_path": str((DATA / acquisition["electrical_path"]).relative_to(ROOT)),
        "dhm_accepted_repetitions": ";".join(map(str, q["dhm"]["accepted_repetitions"])),
        "dhm_rejected_repetitions": ";".join(map(str, q["dhm"]["rejected_repetitions"])),
        "electrical_accepted_repetitions": ";".join(str(x["repetition_index"]) for x in q["electrical_repetitions"] if x["accepted"]),
        "shift_y_pixels": q["registration"]["shift_y_pixels"],
        "shift_x_pixels": q["registration"]["shift_x_pixels"],
        "registration_similarity": q["registration"]["similarity_after_registration"],
        "peer_frequency_sweep_overlap": "unknown; peer acquisition manifest required",
    })
    rows.append(row)
with (OUT / "condition_mapping_50.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

verification = {"date": "2026-10-06", "input_hash_checks": [], "source_hash_checks": []}
for acquisition in provenance["acquisitions"]:
    for kind in ("phase", "electrical"):
        p = Path(acquisition[f"{kind}_path"])
        verification["input_hash_checks"].append({
            "condition_id": acquisition["condition_id"], "kind": kind,
            "matches": sha256(p) == acquisition[f"{kind}_sha256"],
        })
for name, expected in provenance["source_sha256"].items():
    verification["source_hash_checks"].append({
        "file": name, "matches": sha256(ROOT / "Experiment_6/virtual_microscope" / name) == expected,
    })

predicted, measured, represented = [], [], []
per_condition = []
for cid in metrics["split"]["test"]:
    with np.load(RUN / "predictions" / f"{cid}_prediction.npz", allow_pickle=False) as z:
        mask = z["evaluation_mask"].astype(bool)
        prediction = render_harmonics(z["predicted_coefficients"], z["phase_positions_rad"])
        representation = render_harmonics(z["target_coefficients"], z["phase_positions_rad"])
        target = z["measured_dynamic_cycle"]
        predicted.append(prediction[:, mask].ravel())
        measured.append(target[:, mask].ravel())
        represented.append(representation[:, mask].ravel())
        per_condition.append({"condition_id": cid, "representation_circular_rmse_rad": circular_rmse(representation[:, mask], target[:, mask])})
predicted, measured, represented = map(np.concatenate, (predicted, measured, represented))
verification["test_metrics_recomputed"] = {
    "measured_dynamic_circular_rmse_rad": circular_rmse(predicted, measured),
    "measured_dynamic_circular_r2": circular_r2_score(predicted, measured),
    "harmonic_representation_circular_rmse_rad": circular_rmse(represented, measured),
    "sample_count": int(measured.size),
}
verification["test_representation_per_condition"] = per_condition
verification["test_metrics_saved"] = metrics["aggregate_metrics"]["test"]

print("Hash checks, mapping, and metric recomputation complete.", flush=True)
reference = prepare_phase_acquisition(current_paths["M1_1V"], stride=8, harmonics=3)
verification["raw_rebuilds"] = []
examples = ["M1_9V", "M2_10V", "M3_10V"]
fig, axes = plt.subplots(len(examples), 4, figsize=(13, 9), constrained_layout=True)
for i, cid in enumerate(["M1_1V"] + examples):
    before = reference if cid == "M1_1V" else prepare_phase_acquisition(current_paths[cid], stride=8, harmonics=3)
    after, registration = register_prepared_maps(before, reference.fit.dc)
    comparison = {}
    with np.load(DATA / f"{cid}_phase_h3_stride8.npz", allow_pickle=False) as z:
        for name, value in (("cycle", after.cycle), ("dc", after.fit.dc), ("coefficients", after.fit.coefficients)):
            comparison[name] = {"exact_match": bool(np.array_equal(value, z[name])), "max_absolute_difference": float(np.max(np.abs(value - z[name])))}
    verification["raw_rebuilds"].append({"condition_id": cid, "registration": registration, "saved_array_comparison": comparison})
    print(f"Rebuilt {cid}: shift=({registration['shift_y_pixels']}, {registration['shift_x_pixels']}), similarity={registration['similarity_after_registration']:.6f}; {comparison}", flush=True)
    if cid == "M1_1V":
        continue
    row = i - 1
    arrays = [_registration_signature(reference.fit.dc), _registration_signature(before.fit.dc), _registration_signature(after.fit.dc)]
    vmax = max(float(np.max(np.abs(a))) for a in arrays)
    for col, (a, title) in enumerate(zip(arrays, ["Reference M1_1V", f"{cid} before", f"{cid} after"])):
        im = axes[row, col].imshow(a, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axes[row, col].set_title(title, fontsize=10)
        axes[row, col].set_xlabel("Downsampled x pixel")
    diff = arrays[2] - arrays[1]
    axes[row, 3].imshow(diff, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[row, 3].set_title(f"After - before; max |difference|={np.max(np.abs(diff)):.1g}\nshift=(0,0); similarity={registration['similarity_after_registration']:.3f}", fontsize=9)
    axes[row, 3].set_xlabel("Downsampled x pixel")
    axes[row, 0].set_ylabel("Downsampled y pixel")
    fig.colorbar(im, ax=list(axes[row, :]), shrink=0.65, label="DC-gradient signature (algorithm units)")
fig.suptitle("Registration rerun from current raw phase files, 6 Oct 2026\nIdentity transforms leave arrays unchanged; these panels do not validate physical alignment.", fontsize=12)
fig.savefig(OUT / "registration_examples.png", dpi=150)
plt.close(fig)
verification["checkpoint"] = {
    "available_five_mode": str((RUN / "virtual_microscope.pt").relative_to(ROOT)),
    "sha256": sha256(RUN / "virtual_microscope.pt"),
    "original_m1_expected_path_exists": (ROOT / "Experiment_6/Output/m1_two_stage_v1/virtual_microscope_m1.pt").exists(),
}
(OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
print(json.dumps({"input_hash_matches": sum(x['matches'] for x in verification['input_hash_checks']), "source_hash_matches": sum(x['matches'] for x in verification['source_hash_checks']), "recomputed": verification['test_metrics_recomputed']}, indent=2))
