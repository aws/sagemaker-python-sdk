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
"""Warnings for SageMaker features in public preview."""

from __future__ import absolute_import

import os
import sys
import warnings

import sagemaker


class SageMakerPreviewWarning(FutureWarning):
    """A SageMaker feature in public preview: its API or behavior may change.

    A ``FutureWarning``, so it is shown by default. To silence only this warning once
    the preview is accepted::

        import warnings
        from sagemaker.train.common_utils.preview import SageMakerPreviewWarning

        warnings.filterwarnings("ignore", category=SageMakerPreviewWarning)
    """


def _sdk_dirs() -> tuple:
    """The directories of the ``sagemaker`` namespace package.

    One per installed distribution (sagemaker-core, sagemaker-train, ...).
    """
    return tuple(os.path.join(os.path.abspath(path), "") for path in sagemaker.__path__)


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the first frame outside the SDK.

    It is the level as seen by the function that calls ``warnings.warn``.

    A fixed level would point at SDK internals: decorators such as the telemetry
    wrapper add frames, and ``create_version`` reaches ``create`` through two of them.
    Python 3.12's ``skip_file_prefixes`` does this, but the SDK supports 3.10.
    """
    sdk_dirs = _sdk_dirs()
    # Level 1 is the caller of warnings.warn (_warn_preview); start from its caller.
    level, frame = 2, sys._getframe(2)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(sdk_dirs):
        level, frame = level + 1, frame.f_back
    return level


def _warn_preview(feature: str) -> None:
    """Warn that ``feature`` is in public preview, at the customer's call site.

    Python's default filter shows it once per call site, so a loop does not repeat it.
    """
    warnings.warn(
        f"{feature} is in public preview and may change before general availability.",
        SageMakerPreviewWarning,
        stacklevel=_caller_stacklevel(),
    )
