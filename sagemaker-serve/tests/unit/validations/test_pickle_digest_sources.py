"""Tests for where the serve.pkl digest comes from, and how that is reported."""

import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sagemaker.core.remote_function.core.serialization import _MetaData
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.serve.utils.types import ModelServer
from sagemaker.serve.validations.check_integrity import (
    PICKLE_SHA256_ENV_VAR,
    compute_hash,
    perform_integrity_check,
)

SMD_INFERENCE = (
    Path(__file__).parents[3] / "src/sagemaker/serve/model_server/smd/custom_execution_inference.py"
)


def _clean_env():
    env = dict(os.environ)
    env.pop(PICKLE_SHA256_ENV_VAR, None)
    return patch.dict(os.environ, env, clear=True)


class TestIntegrityCheckReportsItsSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.metadata_path = Path(self.tmp.name) / "metadata.json"
        self.buffer = b"serve.pkl contents"

    def test_mismatch_against_the_pinned_digest_names_the_environment_variable(self):
        with patch.dict(os.environ, {PICKLE_SHA256_ENV_VAR: compute_hash(b"other")}):
            with self.assertRaises(ValueError) as ctx:
                perform_integrity_check(self.buffer, self.metadata_path)
        self.assertIn(PICKLE_SHA256_ENV_VAR, str(ctx.exception))
        self.assertIn(
            "Integrity check for the serialized function or data failed", str(ctx.exception)
        )

    def test_mismatch_against_metadata_names_the_file(self):
        self.metadata_path.write_bytes(_MetaData(compute_hash(b"other")).to_json())
        with _clean_env():
            with self.assertRaises(ValueError) as ctx:
                perform_integrity_check(self.buffer, self.metadata_path)
        self.assertIn(str(self.metadata_path), str(ctx.exception))

    def test_pinned_digest_is_logged_at_info(self):
        with patch.dict(os.environ, {PICKLE_SHA256_ENV_VAR: compute_hash(self.buffer)}):
            with self.assertLogs(
                "sagemaker.serve.validations.check_integrity", logging.INFO
            ) as logs:
                perform_integrity_check(self.buffer, self.metadata_path)
        self.assertTrue(any(PICKLE_SHA256_ENV_VAR in line for line in logs.output))
        self.assertFalse(any("WARNING" in line for line in logs.output))

    def test_metadata_fallback_warns_that_it_is_not_tamper_resistant(self):
        self.metadata_path.write_bytes(_MetaData(compute_hash(self.buffer)).to_json())
        with _clean_env():
            with self.assertLogs(
                "sagemaker.serve.validations.check_integrity", logging.INFO
            ) as logs:
                perform_integrity_check(self.buffer, self.metadata_path)
        self.assertTrue(
            any("WARNING" in line and "not tamper-resistant" in line for line in logs.output)
        )


class TestSmdInlinedCheckReadsPinnedDigest(unittest.TestCase):
    """The SMD entrypoint cannot import sagemaker, so its inlined check must read the pin."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.metadata_path = Path(self.tmp.name) / "metadata.json"
        self.buffer = b"serve.pkl contents"
        source = SMD_INFERENCE.read_text()
        # Compile only the helper functions; importing the module starts the container app.
        start = source.index("PICKLE_SHA256_ENV_VAR =")
        end = source.index("def _pickle_file_integrity_check")
        namespace = {}
        header = (
            "import hashlib, hmac, json, logging, os\n"
            "from pathlib import Path\n"
            "logger = logging.getLogger('smd-test')\n"
        )
        exec(compile(header + source[start:end], str(SMD_INFERENCE), "exec"), namespace)
        self.check = namespace["_perform_integrity_check"]
        self.env_name = namespace["PICKLE_SHA256_ENV_VAR"]

    def test_env_var_name_matches_the_sdk_constant(self):
        self.assertEqual(self.env_name, PICKLE_SHA256_ENV_VAR)

    def test_tampered_pickle_with_rewritten_metadata_is_rejected_when_pinned(self):
        tampered = b"tampered"
        self.metadata_path.write_bytes(('{"sha256_hash": "%s"}' % compute_hash(tampered)).encode())
        with patch.dict(os.environ, {self.env_name: compute_hash(self.buffer)}):
            with self.assertRaises(ValueError) as ctx:
                self.check(buffer=tampered, metadata_path=self.metadata_path)
        self.assertIn(self.env_name, str(ctx.exception))

    def test_pinned_digest_needs_no_metadata_file(self):
        with patch.dict(os.environ, {self.env_name: compute_hash(self.buffer)}):
            self.check(buffer=self.buffer, metadata_path=self.metadata_path)

    def test_falls_back_to_metadata_when_not_pinned(self):
        self.metadata_path.write_bytes(
            ('{"sha256_hash": "%s"}' % compute_hash(self.buffer)).encode()
        )
        with _clean_env():
            self.check(buffer=self.buffer, metadata_path=self.metadata_path)
            with self.assertRaises(ValueError) as ctx:
                self.check(buffer=b"other", metadata_path=self.metadata_path)
        self.assertIn(str(self.metadata_path), str(ctx.exception))


class TestBuilderPinsAndResetsTheDigest(unittest.TestCase):
    def _builder(self, server):
        session = Mock()
        session.boto_region_name = "us-east-1"
        session.default_bucket.return_value = "bucket"
        session.default_bucket_prefix = None
        session.config = {}
        session.sagemaker_config = {}
        session.settings = Mock(include_jumpstart_tags=False)
        session.settings._local_download_dir = None
        builder = ModelBuilder(
            model=Mock(),
            model_server=server,
            image_uri="123456789012.dkr.ecr.us-east-1.amazonaws.com/img:latest",
            s3_model_data_url="s3://bucket/model.tar.gz",
            role_arn="arn:aws:iam::123456789012:role/Test",
            instance_type="ml.m5.large",
            sagemaker_session=session,
        )
        builder.region = "us-east-1"
        return builder

    def test_digest_from_an_earlier_build_does_not_carry_over(self):
        builder = self._builder(ModelServer.TORCHSERVE)
        builder.env_vars = {PICKLE_SHA256_ENV_VAR: "a" * 64, "KEEP": "me"}
        seen = {}

        def capture(*args, **kwargs):
            seen.update(builder.env_vars)
            return Mock()

        with patch.object(ModelBuilder, "_build_for_model_server", side_effect=capture):
            builder._build_single_modelbuilder()
        self.assertNotIn(PICKLE_SHA256_ENV_VAR, seen)
        self.assertEqual(seen.get("KEEP"), "me")


if __name__ == "__main__":
    unittest.main()
