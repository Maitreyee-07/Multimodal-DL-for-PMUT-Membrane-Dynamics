import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pmut_dhm.preprocessing import prepare_phase_acquisition, prepare_reference_maps
from pmut_dhm.registration import apply_integer_translation, estimate_integer_translation


def write_map(path: Path, values: np.ndarray) -> None:
    height, width = values.shape
    header = struct.pack("<HIII", 1, 23, width, height) + bytes(9)
    path.write_bytes(header + np.asarray(values, dtype="<f4").tobytes())


class PreprocessingTests(unittest.TestCase):
    def test_translation_registration_recovers_known_shift(self):
        rng = np.random.default_rng(4)
        reference = rng.normal(size=(40, 40)).astype(np.float32)
        moving = apply_integer_translation(reference, (3, -4))
        shift, score = estimate_integer_translation(reference, moving, max_shift_pixels=6)
        self.assertEqual(shift, (-3, 4))
        self.assertGreater(score, 0.8)

    def test_prepares_circular_phase_and_log_intensity_reference_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            phase_path = Path(directory) / "reference_phase.bin"
            intensity_path = Path(directory) / "reference_intensity.bin"
            phase = np.full((4, 5), np.pi / 2, dtype=np.float32)
            intensity = np.full((4, 5), 3.0, dtype=np.float32)
            write_map(phase_path, phase)
            write_map(intensity_path, intensity)
            reference, names = prepare_reference_maps(phase_path, intensity_path)
            self.assertEqual(reference.shape, (3, 4, 5))
            self.assertEqual(names, ("phase_cos", "phase_sin", "intensity_log1p"))
            np.testing.assert_allclose(reference[0], 0.0, atol=1e-6)
            np.testing.assert_allclose(reference[1], 1.0, atol=1e-6)
            np.testing.assert_allclose(reference[2], np.log(4.0), atol=1e-6)

    def test_averages_repetitions_corrects_common_offset_and_excludes_endpoint(self):
        samples = 8
        repetitions = 2
        theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        with tempfile.TemporaryDirectory() as directory:
            bin_directory = Path(directory) / "Bin"
            bin_directory.mkdir()
            for repetition in range(repetitions):
                global_offset = 0.5 * repetition
                for phase_index, phase in enumerate(theta):
                    frame = np.full((20, 20), 0.3 + global_offset, dtype=np.float32)
                    frame[5:15, 5:15] += 0.8 * np.cos(phase) - 0.25 * np.sin(phase)
                    frame = np.angle(np.exp(1j * frame))
                    index = repetition * samples + phase_index
                    write_map(bin_directory / f"{index:05d}_phase.bin", frame)
            endpoint = np.full((20, 20), 0.3 + 1.0, dtype=np.float32)
            endpoint[5:15, 5:15] += 0.8
            endpoint = np.angle(np.exp(1j * endpoint))
            write_map(bin_directory / f"{samples * repetitions:05d}_phase.bin", endpoint)

            prepared = prepare_phase_acquisition(
                Path(directory), samples_per_period=samples, repetitions=repetitions, harmonics=1
            )
            self.assertTrue(prepared.summary.duplicate_endpoint)
            self.assertEqual(prepared.cycle.shape, (8, 20, 20))
            self.assertAlmostEqual(float(prepared.fit.coefficients[0, 10, 10]), 0.8, places=4)
            self.assertAlmostEqual(float(prepared.fit.coefficients[1, 10, 10]), -0.25, places=4)
            self.assertGreater(prepared.summary.repeat_coherence_mean, 0.999)

    def test_rejects_and_records_an_outlying_phase_repetition(self):
        samples = 8
        theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for repetition in range(3):
                for phase_index, phase in enumerate(theta):
                    frame = np.zeros((20, 20), dtype=np.float32)
                    frame[5:15, 5:15] = 0.5 * np.cos(phase)
                    if repetition == 2:
                        frame[5:15, 5:15] += 1.2 * np.sin(3 * phase + 0.4)
                    write_map(root / f"{repetition * samples + phase_index:05d}_phase.bin", frame)
            prepared = prepare_phase_acquisition(
                root, samples_per_period=samples, repetitions=3, harmonics=1
            )
            self.assertEqual(prepared.summary.accepted_repetitions, [1, 2])
            self.assertEqual(prepared.summary.rejected_repetitions, [3])
            self.assertIn("exceeds", prepared.summary.repetition_qc[2]["reason"])


if __name__ == "__main__":
    unittest.main()
