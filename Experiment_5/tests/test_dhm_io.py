import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pmut_dhm.dhm_io import read_dhm_bin, read_dhm_header


def write_bin(path: Path, values: np.ndarray) -> None:
    height, width = values.shape
    header = struct.pack("<HIII", 1, 23, width, height) + bytes(range(9))
    path.write_bytes(header + np.asarray(values, dtype="<f4").tobytes())


class DHMIOTests(unittest.TestCase):
    def test_reads_declared_dimensions_and_preserves_unknown_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "00000_phase.bin"
            expected = np.arange(12, dtype=np.float32).reshape(3, 4)
            write_bin(path, expected)
            header = read_dhm_header(path)
            actual, returned_header = read_dhm_bin(path)
            self.assertEqual((header.width, header.height, header.header_bytes), (4, 3, 23))
            self.assertEqual(header.unknown_bytes, bytes(range(9)))
            self.assertEqual(header, returned_header)
            np.testing.assert_array_equal(actual, expected)

    def test_rejects_payload_length_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.bin"
            path.write_bytes(struct.pack("<HIII", 1, 23, 4, 3) + bytes(9) + bytes(4))
            with self.assertRaisesRegex(ValueError, "expected"):
                read_dhm_header(path)


if __name__ == "__main__":
    unittest.main()
