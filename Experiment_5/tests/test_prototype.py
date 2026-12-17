import tempfile
import unittest
from pathlib import Path

import numpy as np

from pmut_dhm.prototype import METADATA_NAMES, discover_phase_conditions


class PrototypeTests(unittest.TestCase):
    def test_discovers_numeric_voltage_order_and_pairs_artifacts(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            for voltage in (10, 2, 1, 5, 3):
                condition_id = f"M1_{voltage}V"
                np.savez_compressed(
                    directory / f"{condition_id}_phase_h3_stride8.npz",
                    coefficients=np.zeros((6, 4, 4), dtype=np.float32),
                    dc=np.zeros((4, 4), dtype=np.float32),
                    cycle=np.zeros((8, 4, 4), dtype=np.float32),
                    phase_positions_rad=np.linspace(
                        0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32
                    ),
                )
                np.savez_compressed(
                    directory / f"{condition_id}_electrical.npz",
                    sweep_xy=np.zeros((3, 2, 16), dtype=np.float32),
                    voltage_v=np.asarray(float(voltage)),
                    drive_frequency_hz=np.asarray(482510.0),
                    summary_names=np.asarray(METADATA_NAMES[2:]),
                    summary_features=np.zeros(len(METADATA_NAMES) - 2, dtype=np.float32),
                )

            records = discover_phase_conditions(directory)
            self.assertEqual(
                [record.condition_id for record in records],
                ["M1_1V", "M1_2V", "M1_3V", "M1_5V", "M1_10V"],
            )
            self.assertEqual(records[0].metadata.shape, (len(METADATA_NAMES),))


if __name__ == "__main__":
    unittest.main()
