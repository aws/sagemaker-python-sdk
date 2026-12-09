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
"""``DataSet.detect_format`` and ``DataSet.check_format`` read the registered ``source``.

Before this change the format of a registered dataset was readable only through the module
function ``detect_dataset_format(dataset.source)``, and a caller compared the detector name
to the Hub ``DatasetFileFormat`` value by hand.
"""

from __future__ import absolute_import

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from sagemaker.ai_registry.air_constants import DatasetFileFormat, HubContentStatus
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.ai_registry.dataset_format_detector import FormatDetectionOptions

DATA_DIR = Path(__file__).parent / "data" / "format_detection"
READ_BYTES = "sagemaker.ai_registry.dataset_format_detector.S3Downloader.read_bytes"
SFT_BYTES = (DATA_DIR / "valid_open_weights_sft.jsonl").read_bytes()


@pytest.fixture(autouse=True)
def _hub_name():
    # AIRHubEntity.__init__ derives the hub name from STS. The derived name is not under test.
    with patch("sagemaker.ai_registry.air_hub_entity.AIRHub.get_hub_name", return_value="hub"):
        yield


def _session(name):
    # The telemetry decorator reads sagemaker_config from the session of the instance.
    session = Mock(name=name)
    session.sagemaker_config = {}
    return session


def _dataset(source="s3://bucket/train.jsonl", session=None):
    return DataSet(
        name="my-dataset",
        arn="arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/DataSet/my-dataset/1.0.0",
        version="1.0.0",
        status=HubContentStatus.AVAILABLE,
        source=source,
        sagemaker_session=session,
    )


def test_detect_format_reads_the_source_with_the_dataset_session():
    session = _session("sagemaker_session")
    with patch(READ_BYTES, return_value=SFT_BYTES) as read_bytes:
        result = _dataset(session=session).detect_format()

    read_bytes.assert_called_once_with(
        "s3://bucket/train.jsonl", session, byte_range=(0, 1_048_575)
    )
    assert result.format == "hf_prompt_completion"
    assert result.confidence == 1.0
    assert result.lines_sampled == 5


def test_detect_format_keeps_the_session_and_sample_size_of_the_options():
    option_session = Mock(name="option_session")
    options = FormatDetectionOptions(sample_size_bytes=512, sagemaker_session=option_session)
    with patch(READ_BYTES, return_value=SFT_BYTES[:512]) as read_bytes:
        _dataset(session=_session("dataset_session")).detect_format(options)

    read_bytes.assert_called_once_with(
        "s3://bucket/train.jsonl", option_session, byte_range=(0, 511)
    )
    assert options.sagemaker_session is option_session


def test_detect_format_without_a_source_raises():
    with pytest.raises(ValueError, match="has no source"):
        _dataset(source=None).detect_format()


@pytest.mark.parametrize(
    "expected",
    [
        DatasetFileFormat.HF_PROMPT_COMPLETION,
        "HF_Prompt_Completion",
        "open_weights_sft",
        "hf_prompt_completion",
    ],
)
def test_check_format_accepts_the_enum_its_value_a_skill_alias_and_the_detector_name(expected):
    with patch(READ_BYTES, return_value=SFT_BYTES):
        assert _dataset().check_format(expected) is True


def test_check_format_is_false_for_another_known_format():
    with patch(READ_BYTES, return_value=SFT_BYTES):
        assert _dataset().check_format(DatasetFileFormat.HF_PREFERENCE) is False


def test_check_format_rejects_an_unknown_format_before_any_read():
    with patch(READ_BYTES) as read_bytes:
        with pytest.raises(ValueError, match="Unknown dataset format 'Custom'"):
            _dataset().check_format(DatasetFileFormat.CUSTOM)

    read_bytes.assert_not_called()
