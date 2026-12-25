"""Validates the integrity of pickled file with SHA-256 hash."""

from __future__ import absolute_import
import hmac
import hashlib
import logging
import os
from pathlib import Path

from sagemaker.core.remote_function.core.serialization import _MetaData

logger = logging.getLogger(__name__)

# Container environment variable carrying the expected SHA-256 of serve.pkl. It is a digest,
# not a secret. It travels with the model definition (CreateModel), which a writer of the S3
# model artifact cannot change, unlike metadata.json, which is stored next to the pickle.
PICKLE_SHA256_ENV_VAR = "SAGEMAKER_SERVE_PICKLE_SHA256"


def compute_hash(buffer: bytes) -> str:
    """Compute SHA-256 hash of the given buffer."""
    return hashlib.sha256(buffer).hexdigest()


def perform_integrity_check(buffer: bytes, metadata_path: Path):
    """Validates the integrity of bytes by comparing the hash value."""
    actual_hash_value = compute_hash(buffer=buffer)

    # Prefer the digest pinned in the container environment; fall back to metadata.json for
    # models built before the digest was pinned.
    expected_hash_value = os.environ.get(PICKLE_SHA256_ENV_VAR)
    if expected_hash_value:
        source = f"the {PICKLE_SHA256_ENV_VAR} environment variable"
    else:
        if not Path.exists(metadata_path):
            raise ValueError("Path to metadata.json does not exist")

        with open(str(metadata_path), "rb") as md:
            expected_hash_value = _MetaData.from_json(md.read()).sha256_hash
        source = f"{metadata_path}"
        logger.warning(
            "%s is not set; verifying serve.pkl against %s, which is stored next to the "
            "pickle and is not tamper-resistant.",
            PICKLE_SHA256_ENV_VAR,
            source,
        )

    logger.info("Verifying serve.pkl against the digest from %s", source)
    if not hmac.compare_digest(expected_hash_value, actual_hash_value):
        raise ValueError(
            "Integrity check for the serialized function or data failed: the SHA-256 of "
            f"serve.pkl does not match the digest from {source}."
        )
