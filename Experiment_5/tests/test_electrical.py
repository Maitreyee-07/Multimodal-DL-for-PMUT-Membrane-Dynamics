import unittest
import numpy as np
import pandas as pd
from pmut_dhm.electrical import load_processed_sweep


class ElectricalCoverageTests(unittest.TestCase):
    def frame(self):
        f = np.arange(11, dtype=float)
        return pd.DataFrame({"frequency": f, "voltage_V": 1., "chunk": 0,
            "x": 2 * f, "y": -3 * f, "r": 1 + 9 * np.exp(-(f - 5)**2),
            "phase": f * .1, "xstddev": f * .01, "ystddev": f * .02})

    def test_interpolation_keeps_bracketing_samples_outside_selected_window(self):
        detuning, xy, std, _, _ = load_processed_sweep("unused.xlsx", voltage_v=1,
            drive_frequency_hz=5, half_window_hz=2.5, points=4, _source_frame=self.frame())
        np.testing.assert_allclose(xy[0, 0], 2 * (detuning + 5), atol=1e-6)
        np.testing.assert_allclose(std[0, 0], .01 * (detuning + 5), atol=1e-6)

    def test_out_of_coverage_grid_is_rejected_instead_of_clamped(self):
        with self.assertRaisesRegex(ValueError, "exceeds measured"):
            load_processed_sweep("unused.xlsx", voltage_v=1, drive_frequency_hz=5,
                half_window_hz=6, points=4, _source_frame=self.frame())

    def test_rejects_and_records_outlying_electrical_repetition(self):
        frames = []
        for chunk, scale in enumerate((1.0, 1.01, 8.0)):
            frame = self.frame().copy()
            frame["chunk"] = chunk
            for column in ("x", "y", "r"):
                frame[column] *= scale
            frames.append(frame)
        result = load_processed_sweep(
            "unused.xlsx", voltage_v=1, drive_frequency_hz=5,
            half_window_hz=2.5, points=8, _source_frame=pd.concat(frames), _return_qc=True,
        )
        _, xy, _, _, _, qc = result
        self.assertEqual(xy.shape[0], 2)
        self.assertEqual([item["accepted"] for item in qc], [True, True, False])
        self.assertIn("exceeds", qc[2]["reason"])


if __name__ == "__main__":
    unittest.main()
