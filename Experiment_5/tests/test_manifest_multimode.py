import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pmut_dhm.manifest import build_manifest


class MultimodeManifestTests(unittest.TestCase):
    def test_mode_can_be_in_parent_and_voltage_in_child_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            acquisition = root / "dhm" / "M2" / "1V" / "Bin"
            acquisition.mkdir(parents=True)
            values = np.zeros((4, 5), dtype="<f4")
            header = struct.pack("<HIII", 1, 23, 5, 4) + bytes(9)
            (acquisition / "00000_phase.bin").write_bytes(header + values.tobytes())
            (root / "sweep.xlsx").touch()
            (root / "fixed.xlsx").touch()
            config = {
                "project_root": ".",
                "dhm_root": "dhm",
                "samples_per_period": 1,
                "repetitions": 1,
                "modes": {"M2": {"frequency_hz": 100.0, "sweep_workbook": "sweep.xlsx", "fixed_workbook": "fixed.xlsx"}},
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            records = build_manifest(config_path)
            self.assertEqual([record.condition_id for record in records], ["M2_1V"])
            self.assertTrue(records[0].usable_for_phase_baseline)


if __name__ == "__main__":
    unittest.main()
