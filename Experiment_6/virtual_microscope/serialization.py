"""Portable JSON: undefined scores are null rather than nonstandard NaN tokens."""
import json
from pathlib import Path
import numpy as np


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, payload):
    Path(path).write_text(json.dumps(clean_json(payload), indent=2, allow_nan=False), encoding="utf-8")
