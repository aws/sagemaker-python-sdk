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
"""The new labeling options and entry points are marked experimental and emit telemetry."""

from __future__ import absolute_import

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sagemaker.core.experimental import (
    SageMakerExperimentalWarning,
    is_experimental,
    list_experimental,
)
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import gold_size
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import _auto_label
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

NEW_SHAPES = [
    "ImageRetrieval",
    "ImageField",
    "Detection",
    "ImageQuality",
    "ImageEmbedding",
    "TrainedVote",
    "Masks",
    "Ner",
    "Reruns",
    "ReviewContradictedLabels",
    "SourceAgreement",
    "DetectionLabelingOptions",
]


@pytest.mark.parametrize("name", NEW_SHAPES)
def test_each_new_option_shape_is_experimental(name):
    assert is_experimental(getattr(S, name))


def test_the_entry_points_are_experimental():
    assert is_experimental(_auto_label.auto_label) and is_experimental(gold_size.check_gold_size)


@pytest.mark.parametrize("fn", ["prepare_round", "build_labeling_request"])
def test_each_new_round_parameter_is_experimental_and_the_old_ones_are_not(fn):
    marked = {k.rsplit(".", 1)[-1] for k in list_experimental()}
    assert len(LR.EXPERIMENTAL_REQUEST_OPTIONS) == 21
    for name in LR.EXPERIMENTAL_REQUEST_OPTIONS:
        assert f"{fn}({name})" in marked, name
    assert f"{fn}(task)" not in marked


REQUIRED = dict(
    spec="x", input_data="x", out="x", project_dir="x", stage="dev", generation_model_id="m"
)


def test_a_new_parameter_warns_only_when_it_is_passed():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(DataPreparerOperatorError):
            R.prepare_round(**REQUIRED)
    assert not [w for w in seen if issubclass(w.category, SageMakerExperimentalWarning)]
    with pytest.warns(SageMakerExperimentalWarning, match="'masks'"):
        with pytest.raises(DataPreparerOperatorError):
            R.prepare_round(**REQUIRED, masks="{}")


@pytest.mark.parametrize(
    "call",
    [
        lambda: gold_size.check_gold_size(
            SimpleNamespace(document={"GenerationConfig": {"DatasetOptions": {"Config": {}}}})
        ),
        lambda: _auto_label.auto_label([], ["a", "b"], 0.5, project_dir="p", s3_prefix="s3://b/",
                                       role_arn="r", region="us-west-2", text_field="t"),
    ],
    ids=["check_gold_size", "auto_label"],
)  # fmt: skip
def test_the_entry_points_emit_data_preparation_telemetry(call):
    from sagemaker.core.telemetry.constants import Feature
    from sagemaker.core.telemetry.telemetry_logging import FEATURE_TO_CODE

    with patch("sagemaker.core.telemetry.telemetry_logging._send_telemetry_request") as send:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SageMakerExperimentalWarning)
            with pytest.raises(DataPreparerOperatorError):
                call()
    assert send.call_count == 1
    assert FEATURE_TO_CODE[str(Feature.DATA_PREPARATION)] in send.call_args[0][1]
