import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, mock_open
from sagemaker.core.remote_function.core.serialization import _MetaData
from sagemaker.serve.validations.check_integrity import (
    PICKLE_SHA256_ENV_VAR,
    compute_hash,
    perform_integrity_check,
)


class TestCheckIntegrity(unittest.TestCase):
    def test_compute_hash(self):
        buffer = b"test data"
        hash_value = compute_hash(buffer)
        self.assertIsInstance(hash_value, str)
        self.assertEqual(len(hash_value), 64)

    def test_compute_hash_consistency(self):
        buffer = b"test data"
        hash1 = compute_hash(buffer)
        hash2 = compute_hash(buffer)
        self.assertEqual(hash1, hash2)

    def test_compute_hash_different_data(self):
        hash1 = compute_hash(b"data1")
        hash2 = compute_hash(b"data2")
        self.assertNotEqual(hash1, hash2)

    @patch("pathlib.Path.exists")
    @patch("builtins.open", new_callable=mock_open, read_data=b'{"sha256_hash": "test_hash"}')
    @patch("sagemaker.serve.validations.check_integrity._MetaData.from_json")
    def test_perform_integrity_check_failure(self, mock_metadata, mock_file, mock_exists):
        mock_exists.return_value = True
        mock_meta = type("obj", (object,), {"sha256_hash": "wrong_hash"})()
        mock_metadata.return_value = mock_meta

        with self.assertRaises(ValueError):
            perform_integrity_check(b"test", Path("/tmp/metadata.json"))

    def test_perform_integrity_check_missing_metadata(self):
        with self.assertRaises(ValueError, msg="Path to metadata.json does not exist"):
            perform_integrity_check(b"test", Path("/nonexistent/metadata.json"))


class TestPinnedDigest(unittest.TestCase):
    """The digest pinned in the container environment takes precedence over metadata.json."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.metadata_path = Path(self.tmp.name) / "metadata.json"
        self.original = b"original serve.pkl"
        self.tampered = b"tampered serve.pkl"

    def _write_metadata(self, buffer):
        self.metadata_path.write_bytes(_MetaData(compute_hash(buffer)).to_json())

    def test_tampered_pickle_with_rewritten_metadata_is_rejected_when_digest_is_pinned(self):
        # An attacker who can write the model artifact replaces both files consistently.
        self._write_metadata(self.tampered)
        env = {PICKLE_SHA256_ENV_VAR: compute_hash(self.original)}
        with patch.dict(os.environ, env):
            with self.assertRaises(ValueError):
                perform_integrity_check(self.tampered, self.metadata_path)

    def test_pinned_digest_accepts_the_original_pickle(self):
        env = {PICKLE_SHA256_ENV_VAR: compute_hash(self.original)}
        with patch.dict(os.environ, env):
            perform_integrity_check(self.original, self.metadata_path)  # no metadata.json needed

    def test_falls_back_to_metadata_when_digest_is_not_pinned(self):
        self._write_metadata(self.original)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(PICKLE_SHA256_ENV_VAR, None)
            perform_integrity_check(self.original, self.metadata_path)
            with self.assertRaises(ValueError):
                perform_integrity_check(self.tampered, self.metadata_path)

    def test_empty_pinned_digest_falls_back_to_metadata(self):
        self._write_metadata(self.original)
        with patch.dict(os.environ, {PICKLE_SHA256_ENV_VAR: ""}):
            perform_integrity_check(self.original, self.metadata_path)


if __name__ == "__main__":
    unittest.main()
