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
"""``results.target`` and ``endpoint_kept`` (contract gap 2)."""

import pytest

from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.results import (
    PromptOptimizationResults,
    results_document,
    target_summary,
)
from sagemaker.train.prompt_optimization.target import EndpointSource, TargetRef

HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/m-id/1.0.0"
PACKAGE = "arn:aws:sagemaker:us-west-2:111111111111:model-package/grp/3"
EP_ARN = "arn:aws:sagemaker:us-west-2:111111111111:endpoint/po-r1"


def _ctx(**kw):
    base = dict(project_name="p", model="us.amazon.nova-lite-v1:0", run_id="r1")
    base.update(kw)
    return RunContext(**base)


@pytest.mark.parametrize("cleanup, kept", [(False, "po-r1"), (True, None)])
def test_a_deployed_hub_endpoint_is_kept_only_without_cleanup(cleanup, kept):
    # Finalize sees the deployed endpoint only by its ARN (an EXISTING-style ref).
    ref = TargetRef(identifier=EP_ARN, source=EndpointSource.EXISTING)
    target = target_summary(_ctx(model=HUB, cleanup_after_run=cleanup, target_ref=ref))
    assert target == {
        "kind": "hub",
        "identifier": HUB,
        "endpoint_name": "po-r1",
        "inference_component": None,
        "endpoint_kept": kept,
    }


def test_a_model_package_names_its_one_component():
    target = target_summary(_ctx(model=PACKAGE, cleanup_after_run=False))
    assert (target["kind"], target["endpoint_name"]) == ("package", "po-r1")
    assert (target["inference_component"], target["endpoint_kept"]) == ("po-r1", "po-r1")


def test_a_callers_endpoint_is_never_kept_by_the_run():
    target = target_summary(
        _ctx(
            model="prod-ep",
            endpoint_name="prod-ep",
            inference_component="ic",
            cleanup_after_run=False,
        )
    )
    assert target == {
        "kind": "endpoint",
        "identifier": "prod-ep",
        "endpoint_name": "prod-ep",
        "inference_component": "ic",
        "endpoint_kept": None,
    }


def test_a_bedrock_model_deploys_nothing():
    target = target_summary(_ctx(cleanup_after_run=False))
    assert target["kind"] == "bedrock" and target["endpoint_kept"] is None


def test_results_read_target_from_the_document_and_tolerate_older_files():
    doc = results_document(_ctx(model=HUB, cleanup_after_run=False))
    assert PromptOptimizationResults.from_document(doc).target["endpoint_kept"] == "po-r1"
    doc.pop("target")
    assert PromptOptimizationResults.from_document(doc).target is None
