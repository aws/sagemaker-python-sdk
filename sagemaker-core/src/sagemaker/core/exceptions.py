# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Custom exception classes for Sagemaker SDK"""

from __future__ import absolute_import

from botocore.exceptions import ClientError


class DefaultBucketOwnershipError(ClientError, ValueError):
    """Raised when the SDK cannot prove that the caller owns the SDK-derived default bucket.

    The default bucket name ``sagemaker-{region}-{account_id}`` is predictable, so another
    AWS account can pre-create it (bucket sniping) and grant the victim access. Every SDK
    flow that falls back to the default bucket must therefore refuse the bucket unless S3
    confirms the caller's account owns it. This exception is raised in three situations:

    * S3 reports the bucket exists but is owned by another account (``403`` with
      ``ExpectedBucketOwner``).
    * The caller's account id could not be resolved from STS, so ownership cannot be
      asserted. The SDK fails closed rather than using the bucket unverified.
    * S3 returned an unexpected response to the ownership probe.

    It subclasses both :class:`botocore.exceptions.ClientError` (so ``except ClientError``
    and ``e.response["Error"]["Code"] == "403"`` keep working for callers written against
    earlier releases, which surfaced the raw S3 error) and :class:`ValueError` (the type the
    ``sagemaker-train`` guards raised before they were unified here).

    Args:
        bucket (str): The default bucket name that was refused.
        expected_owner (str): The caller's account id, or ``None`` if it could not be resolved.
        reason (str): Human-readable explanation of why ownership could not be verified.
        operation_name (str): The S3 operation that was being attempted (default: HeadBucket).
    """

    def __init__(self, bucket, expected_owner, reason, operation_name="HeadBucket"):
        self.bucket = bucket
        self.expected_owner = expected_owner
        self.reason = reason
        owner = expected_owner or "<unresolved>"
        message = (
            f"SageMaker Python SDK refused to use bucket '{bucket}' as the default bucket: "
            f"{reason} The default bucket name is predictable, so the SDK only uses it after "
            f"confirming it is owned by account {owner}. To unblock, pass an explicit bucket "
            "(``Session(default_bucket=...)`` or ``DefaultS3Bucket`` in the sagemaker_config "
            "file) or remove the conflicting bucket."
        )
        # ``ClientError.__init__`` formats its own message from the error response; carry the
        # full explanation as the error message so ``str(e)`` is informative either way.
        error_response = {"Error": {"Code": "403", "Message": message}}
        ClientError.__init__(self, error_response, operation_name)


class UnexpectedStatusException(ValueError):
    """Raised when resource status is not expected and thus not allowed for further execution"""

    def __init__(self, message, allowed_statuses, actual_status):
        self.allowed_statuses = allowed_statuses
        self.actual_status = actual_status
        super(UnexpectedStatusException, self).__init__(message)


class CapacityError(UnexpectedStatusException):
    """Raised when resource status is not expected and fails with a reason of CapacityError"""


class AsyncInferenceError(Exception):
    """The base exception class for Async Inference exceptions."""

    fmt = "An unspecified error occurred"

    def __init__(self, **kwargs):
        msg = self.fmt.format(**kwargs)
        Exception.__init__(self, msg)
        self.kwargs = kwargs


class ObjectNotExistedError(AsyncInferenceError):
    """Raised when Amazon S3 object not exist in the given path"""

    fmt = "Object not exist at {output_path}. {message}"

    def __init__(self, message, output_path):
        super().__init__(message=message, output_path=output_path)


class PollingTimeoutError(AsyncInferenceError):
    """Raised when wait longer than expected and no result object in Amazon S3 bucket yet"""

    fmt = "No result at {output_path} after polling for {seconds} seconds. {message}"

    def __init__(self, message, output_path, seconds):
        super().__init__(message=message, output_path=output_path, seconds=seconds)


class UnexpectedClientError(AsyncInferenceError):
    """Raised when ClientError's error code is not expected"""

    fmt = "Encountered unexpected client error: {message}"

    def __init__(self, message):
        super().__init__(message=message)


class AutoMLStepInvalidModeError(Exception):
    """Raised when the automl mode passed into AutoMLStep in invalid"""

    fmt = (
        "Mode in AutoMLJobConfig must be defined for AutoMLStep. "
        "AutoMLStep currently only supports ENSEMBLING mode"
    )

    def __init__(self, **kwargs):
        msg = self.fmt.format(**kwargs)
        Exception.__init__(self, msg)
        self.kwargs = kwargs


class AsyncInferenceModelError(AsyncInferenceError):
    """Raised when model returns errors for failed requests"""

    fmt = "Model returned error: {message} "

    def __init__(self, message):
        super().__init__(message=message)


class ModelStreamError(Exception):
    """Raised when invoke_endpoint_with_response_stream Response returns ModelStreamError"""

    def __init__(self, message="An error occurred", code=None):
        self.message = message
        self.code = code
        if code is not None:
            super().__init__(f"{message} (Code: {code})")
        else:
            super().__init__(message)


class InternalStreamFailure(Exception):
    """Raised when invoke_endpoint_with_response_stream Response returns InternalStreamFailure"""

    def __init__(self, message="An error occurred"):
        self.message = message
        super().__init__(self.message)
