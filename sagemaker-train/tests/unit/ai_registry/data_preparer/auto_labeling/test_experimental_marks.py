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
"""The new labeling options are marked experimental."""

from __future__ import absolute_import

import warnings

import pytest

from sagemaker.core.experimental import (
    SageMakerExperimentalWarning,
    is_experimental,
    list_experimental,
)
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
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
