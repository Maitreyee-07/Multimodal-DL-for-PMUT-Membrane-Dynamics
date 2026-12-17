"""Readers for Lyncee Tec/Koala DHM binary maps.

The known files have a variable-length header whose first fourteen bytes encode
the format version, header length, width and height.  Unknown header bytes are
preserved rather than interpreted speculatively.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DHMBinHeader:
    format_version: int
    header_bytes: int
    width: int
    height: int
    unknown_bytes: bytes
    raw: bytes

    @property
    def expected_file_bytes(self) -> int:
        return self.header_bytes + self.width * self.height * 4


def read_dhm_header(path: str | Path) -> DHMBinHeader:
    """Read and validate the non-payload portion of a DHM ``.bin`` map."""

    source = Path(path)
    with source.open("rb") as stream:
        prefix = stream.read(14)
        if len(prefix) != 14:
            raise ValueError(f"{source} is too short to contain a DHM header")
        format_version = struct.unpack_from("<H", prefix, 0)[0]
        header_bytes = struct.unpack_from("<I", prefix, 2)[0]
        width, height = struct.unpack_from("<II", prefix, 6)
        if header_bytes < 14:
            raise ValueError(f"{source} declares invalid header length {header_bytes}")
        if width <= 0 or height <= 0:
            raise ValueError(f"{source} declares invalid dimensions {width} x {height}")
        remainder = stream.read(header_bytes - 14)
        if len(remainder) != header_bytes - 14:
            raise ValueError(f"{source} has a truncated DHM header")
    raw = prefix + remainder
    header = DHMBinHeader(
        format_version=format_version,
        header_bytes=header_bytes,
        width=width,
        height=height,
        unknown_bytes=remainder,
        raw=raw,
    )
    actual_bytes = source.stat().st_size
    if actual_bytes != header.expected_file_bytes:
        raise ValueError(
            f"{source} has {actual_bytes} bytes; expected "
            f"{header.expected_file_bytes} for {width} x {height} float32 payload"
        )
    return header


def read_dhm_bin(
    path: str | Path,
    *,
    roi: tuple[slice, slice] | None = None,
    stride: int = 1,
) -> tuple[np.ndarray, DHMBinHeader]:
    """Read one little-endian float32 DHM map.

    ``roi`` is applied before ``stride``.  A copy is returned so callers do not
    retain an open memory map.
    """

    if stride < 1:
        raise ValueError("stride must be at least 1")
    source = Path(path)
    header = read_dhm_header(source)
    payload = np.memmap(
        source,
        dtype="<f4",
        mode="r",
        offset=header.header_bytes,
        shape=(header.height, header.width),
    )
    view = payload if roi is None else payload[roi]
    if stride != 1:
        view = view[::stride, ::stride]
    result = np.array(view, dtype=np.float32, copy=True)
    del payload
    if not np.isfinite(result).all():
        raise ValueError(f"{source} contains non-finite map values")
    return result, header


def list_maps(directory: str | Path, kind: str) -> list[Path]:
    """Return numerically ordered DHM maps such as ``*_phase.bin``."""

    paths = list(Path(directory).glob(f"*_{kind}.bin"))

    def frame_number(path: Path) -> tuple[int, str]:
        token = path.stem.split("_", 1)[0]
        return (int(token) if token.isdigit() else 2**31, path.name)

    return sorted(paths, key=frame_number)


def validate_consistent_headers(paths: Iterable[str | Path]) -> DHMBinHeader:
    """Require every map to have the same format and dimensions."""

    iterator = iter(paths)
    try:
        first_path = next(iterator)
    except StopIteration as exc:
        raise ValueError("no DHM maps were supplied") from exc
    first = read_dhm_header(first_path)
    key = (first.format_version, first.header_bytes, first.width, first.height)
    for path in iterator:
        current = read_dhm_header(path)
        current_key = (
            current.format_version,
            current.header_bytes,
            current.width,
            current.height,
        )
        if current_key != key:
            raise ValueError(f"inconsistent DHM header in {path}: {current_key} != {key}")
    return first
