from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from virtual_microscope.training import _check_output_directory, train_virtual_microscope


class OutputDirectoryTests(unittest.TestCase):
    def test_empty_nested_directories_are_reusable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            _check_output_directory(root)
            (root / "predictions/nested").mkdir(parents=True)
            _check_output_directory(root)

    def test_existing_result_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            (root / "predictions").mkdir(parents=True)
            artifact = root / "predictions/saved.npz"
            artifact.write_bytes(b"existing result")
            with self.assertRaises(FileExistsError):
                _check_output_directory(root)
            self.assertEqual(artifact.read_bytes(), b"existing result")

    def test_invalid_data_creates_no_output_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            with patch("virtual_microscope.training.load_acquisitions", side_effect=ValueError("invalid data")):
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "invalid data"):
                        train_virtual_microscope(temporary, root, device_name="cpu", create_plots=False)
                    self.assertFalse(root.exists())
                (root / "predictions").mkdir(parents=True)
                with self.assertRaisesRegex(ValueError, "invalid data"):
                    train_virtual_microscope(temporary, root, device_name="cpu", create_plots=False)


if __name__ == "__main__":
    unittest.main()
