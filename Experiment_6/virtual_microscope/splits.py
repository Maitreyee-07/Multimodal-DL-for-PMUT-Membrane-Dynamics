"""Deterministic group-safe splits. Outer test data never select models."""
import json
import numpy as np


def validate_split(records, split):
    if set(split) != {"train", "validation", "test"} or any(not isinstance(v, list) or not v or any(not isinstance(i, str) for i in v) for v in split.values()):
        raise ValueError("Split requires nonempty train, validation and test lists")
    all_ids = [item for values in split.values() for item in values]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != {r.condition_id for r in records}:
        raise ValueError("Split overlap, duplicate IDs, missing IDs or unknown IDs")
    owners = {}
    calibration = set(split["train"])
    for r in records:
        owner = next(k for k, v in split.items() if r.condition_id in v)
        # Explicit groups AND matching physical operating conditions cannot cross splits.
        keys = [("group", r.group_id or r.condition_id),
                ("condition", r.device_id, r.session_id, r.mode, round(r.voltage_v, 5), round(float(r.metadata[1]), 1))]
        for key in keys:
            if key in owners and owners[key] != owner:
                raise ValueError(f"Repeated/grouped condition crosses splits: {r.condition_id}")
            owners[key] = owner
        if r.mask_provenance != "full_field":
            for info in json.loads(r.mask_provenance):
                for spec in json.loads(info or "{}").values():
                    if spec.get("scope") == "training_calibration" and not set(spec["calibration_ids"]).issubset(calibration):
                        raise ValueError("Mask calibration uses non-training acquisitions")
    return split


def grouped_default_split(records):
    # Hold whole voltage levels across all selected modes/devices.
    voltages = sorted({r.voltage_v for r in records})
    if len(voltages) < 3:
        raise ValueError("Need three voltage levels or supply an explicit group-safe split")
    split = {"train": [], "validation": [], "test": []}
    for r in records:
        key = "test" if r.voltage_v == voltages[-1] else "validation" if r.voltage_v == voltages[-2] else "train"
        split[key].append(r.condition_id)
    return validate_split(records, split)


def make_folds(records, *, strategy="voltage", blocks=3):
    if strategy not in ("voltage", "frequency"):
        raise ValueError("Unknown cross-validation strategy")
    value = (lambda r: r.voltage_v) if strategy == "voltage" else (lambda r: float(r.metadata[1]))
    levels = sorted({value(r) for r in records})
    if len(levels) < 3:
        raise ValueError("Cross-validation requires at least three distinct voltage/frequency levels")
    if strategy == "frequency":
        if len({r.mode for r in records}) != 1:
            raise ValueError("Blocked-frequency validation must select one mode")
        if blocks < 3 or blocks > len(levels):
            raise ValueError("Frequency blocks must be between 3 and the number of frequencies")
        groups = [set(a.tolist()) for a in np.array_split(levels, blocks)]
    else:
        groups = [{v} for v in levels]
    result = []
    for index, test_values in enumerate(groups):
        validation_values = groups[(index + 1) % len(groups)]
        split = {"train": [], "validation": [], "test": []}
        for r in records:
            key = "test" if value(r) in test_values else "validation" if value(r) in validation_values else "train"
            split[key].append(r.condition_id)
        validate_split(records, split)
        training_values = [value(r) for r in records if r.condition_id in split["train"]]
        result.append({"fold": index, "test_values": sorted(test_values),
                       "regime": "extrapolation" if min(test_values) < min(training_values) or max(test_values) > max(training_values) else "interpolation",
                       "split": split})
    return result
