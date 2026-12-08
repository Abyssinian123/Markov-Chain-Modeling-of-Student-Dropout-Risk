import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from dropout_markov.data import download_data, verify_data
from dropout_markov.references import compare_all


class DataAndReferenceTests(unittest.TestCase):
    def test_download_validates_every_member_before_installing(self):
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w") as archive:
            archive.writestr("nested/a.csv", b"x\n1\n")
            archive.writestr("nested/b.csv", b"unexpected\n")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            (root / "data/checksums.json").write_text(
                json.dumps(
                    {"sha256": {"a.csv": hashlib.sha256(b"x\n1\n").hexdigest(), "b.csv": "0" * 64}}
                )
            )
            with patch("dropout_markov.data.urlopen", return_value=io.BytesIO(blob.getvalue())):
                with self.assertRaisesRegex(ValueError, "snapshot differs"):
                    download_data(root)
            self.assertEqual(list((root / "data/raw").glob("*.csv")), [])

    def test_existing_inputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/raw").mkdir(parents=True)
            (root / "data/checksums.json").write_text(json.dumps({"sha256": {"a.csv": "0" * 64}}))
            target = root / "data/raw/a.csv"
            target.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                download_data(root)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_data(root)
            self.assertEqual(target.read_bytes(), b"keep")

    def test_optional_references_are_explicitly_not_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "outputs/reproduction").mkdir(parents=True)
            comparison = compare_all({}, {}, root)
            self.assertTrue(comparison.empty)
            status = (root / "outputs/reproduction/reference_availability.csv").read_text()
            self.assertIn("NOT_RUN", status)
