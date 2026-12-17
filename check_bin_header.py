"""
Dump the full binary header of DHM .bin files to find any frequency info.

The known header layout (14 bytes):
  Bytes 0-1:   format_version (uint16 LE)
  Bytes 2-5:   header_length  (uint32 LE)
  Bytes 6-9:   width          (uint32 LE)
  Bytes 10-13: height         (uint32 LE)

Bytes 14-22 (9 bytes) are "unknown" -- let's decode them every way possible.
"""

import struct
from pathlib import Path

DHM_ROOT = Path(r"Dataset\DHM\M1_841_52kHZ")


def dump_header(filepath: Path):
    with open(filepath, "rb") as f:
        header = f.read(23)

    print(f"\nFile: {filepath.name}")
    print(f"  Raw header (23 bytes): {header.hex(' ')}")

    # Known fields
    fmt_ver = struct.unpack_from("<H", header, 0)[0]
    hdr_len = struct.unpack_from("<I", header, 2)[0]
    width   = struct.unpack_from("<II", header, 6)[0]
    height  = struct.unpack_from("<II", header, 6)[1]
    print(f"  Format version : {fmt_ver}")
    print(f"  Header length  : {hdr_len} bytes")
    print(f"  Width x Height : {width} x {height}")

    # Unknown 9 bytes (offset 14 to 22)
    unk = header[14:]
    print(f"  Unknown bytes  : {unk.hex(' ')}  (raw)")
    print(f"  As ASCII       : {repr(unk)}")

    # Try every possible numeric interpretation
    print(f"  --- Trying numeric decodings of unknown 9 bytes ---")

    # Single byte values
    print(f"  As uint8s      : {list(unk)}")

    # Try uint16 pairs (we can fit 4 uint16s in 8 bytes)
    for i in range(0, 8, 2):
        val_le = struct.unpack_from("<H", unk, i)[0]
        val_be = struct.unpack_from(">H", unk, i)[0]
        print(f"  uint16 @ offset {14+i}: LE={val_le}  BE={val_be}")

    # Try uint32 (we can fit 2 uint32s in 8 bytes)
    for i in range(0, 8, 4):
        val_le = struct.unpack_from("<I", unk, i)[0]
        val_be = struct.unpack_from(">I", unk, i)[0]
        print(f"  uint32 @ offset {14+i}: LE={val_le}  BE={val_be}")

    # Try float32 (2 floats in 8 bytes)
    for i in range(0, 8, 4):
        val_le = struct.unpack_from("<f", unk, i)[0]
        val_be = struct.unpack_from(">f", unk, i)[0]
        print(f"  float32 @ offset {14+i}: LE={val_le:.6g}  BE={val_be:.6g}")

    # Try float64 (1 double in 8 bytes)
    val_le = struct.unpack_from("<d", unk, 0)[0]
    val_be = struct.unpack_from(">d", unk, 0)[0]
    print(f"  float64 @ offset 14: LE={val_le:.6g}  BE={val_be:.6g}")

    # Also try reading the FULL header (all 23 bytes) as various float offsets
    # in case frequency is packed differently
    print(f"  --- Trying float32 at every offset in full 23-byte header ---")
    for i in range(0, 20):
        val = struct.unpack_from("<f", header, i)[0]
        # Only print if it looks like it could be a frequency (100-10000 kHz range)
        if 50 < abs(val) < 10000 and val != width and val != height:
            print(f"  float32 @ byte {i}: {val:.4f}  (could be {val:.2f} kHz?)")

    # Try float64 at every offset
    for i in range(0, 15):
        val = struct.unpack_from("<d", header, i)[0]
        if 50 < abs(val) < 10000:
            print(f"  float64 @ byte {i}: {val:.4f}  (could be {val:.2f} kHz?)")


def main():
    base = Path(__file__).parent / DHM_ROOT

    # Check a few files from different voltages
    samples = [
        base / "M1_1V"  / "Bin" / "00000_phase.bin",
        base / "M1_1V"  / "Bin" / "00001_phase.bin",
        base / "M1_5V"  / "Bin" / "00000_phase.bin",
        base / "M1_10V" / "Bin" / "00000_phase.bin",
        base / "M1_10V" / "Bin" / "00192_phase.bin",
    ]

    for p in samples:
        if p.exists():
            dump_header(p)
        else:
            print(f"NOT FOUND: {p}")

    # Also check if headers differ between files
    print("\n" + "=" * 70)
    print("HEADER COMPARISON: Are all headers identical?")
    print("=" * 70)

    all_headers = {}
    for vdir in sorted(base.iterdir()):
        if not vdir.is_dir() or not vdir.name.startswith("M1_"):
            continue
        bin_dir = vdir / "Bin"
        if not bin_dir.exists():
            continue
        first_file = sorted(bin_dir.glob("*_phase.bin"))[0]
        with open(first_file, "rb") as f:
            hdr = f.read(23)
        all_headers[vdir.name] = hdr

    unique = set(all_headers.values())
    if len(unique) == 1:
        print(f"  All {len(all_headers)} voltage folders have IDENTICAL 23-byte headers.")
        print(f"  -> No per-condition frequency or voltage is encoded in the header.")
    else:
        print(f"  Found {len(unique)} DIFFERENT headers across {len(all_headers)} folders:")
        for name, hdr in all_headers.items():
            print(f"    {name}: {hdr.hex(' ')}")


if __name__ == "__main__":
    main()
