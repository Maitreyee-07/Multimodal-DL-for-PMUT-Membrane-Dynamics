"""Electrical-to-DHM data preparation and modelling utilities."""

from .dhm_io import DHMBinHeader, read_dhm_bin, read_dhm_header
from .harmonics import (
    HarmonicFit,
    SequenceLayout,
    fit_harmonics,
    infer_sequence_layout,
    render_harmonics,
)

__all__ = [
    "DHMBinHeader",
    "HarmonicFit",
    "SequenceLayout",
    "fit_harmonics",
    "infer_sequence_layout",
    "read_dhm_bin",
    "read_dhm_header",
    "render_harmonics",
]

__version__ = "0.1.0"
