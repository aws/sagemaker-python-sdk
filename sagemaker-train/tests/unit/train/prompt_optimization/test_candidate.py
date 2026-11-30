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
"""PromptOptimizationCandidate (S4): four constructors and the RunContext mapping."""

from types import SimpleNamespace

import pytest

from sagemaker.train.prompt_optimization.candidate import PromptOptimizationCandidate as C

HUB = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/meta-llama-3/1.0.0"
PKG = "arn:aws:sagemaker:us-west-2:123456789012:model-package/my-group/3"
ROLE = "arn:aws:iam::123456789012:role/exec"


def test_from_hub_model_maps_to_the_deploy_fields():
    cand = C.from_hub_model(HUB, accept_eula=True, instance_type="ml.g5.2xlarge")
    assert cand.kind == "hub" and cand.cleanup_after_run is True
    assert cand.run_fields(role=ROLE) == {
        "model": HUB,
        "endpoint_name": None,
        "inference_component": None,
        "deploy_accept_eula": True,
        "deploy_instance_type": "ml.g5.2xlarge",
        "deploy_config_name": None,
        "deploy_role": ROLE,
    }
    own = C.from_hub_model(HUB, model_execution_role=ROLE.replace("exec", "mine"))
    assert own.run_fields(role=ROLE)["deploy_role"].endswith("/mine")


def test_from_hub_model_carries_a_hosting_config_name_to_the_deploy_fields():
    cand = C.from_hub_model(HUB, hosting_config_name="lmi-optimized")
    assert cand.hosting_config_name == "lmi-optimized"
    assert cand.run_fields(role=ROLE)["deploy_config_name"] == "lmi-optimized"
    # None keeps today's behavior: the hub's top-ranked config.
    default = C.from_hub_model(HUB)
    assert default.hosting_config_name is None
    assert default.run_fields(role=ROLE)["deploy_config_name"] is None


def test_hosting_config_name_is_stripped():
    assert C.from_hub_model(HUB, hosting_config_name=" lmi \n").hosting_config_name == "lmi"


def test_hosting_config_name_is_refused_for_a_private_hub():
    private = HUB.replace("SageMakerPublicHub", "my-private-hub")
    with pytest.raises(ValueError, match="only supported for models in the SageMakerPublicHub"):
        C.from_hub_model(private, hosting_config_name="lmi")
    # Without a name a private hub model is unchanged.
    assert C.from_hub_model(private).hosting_config_name is None


@pytest.mark.parametrize("bad", ["", "  ", 3, ["a"]])
def test_from_hub_model_rejects_a_malformed_hosting_config_name(bad):
    with pytest.raises(ValueError, match="hosting_config_name must be a non-empty string"):
        C.from_hub_model(HUB, hosting_config_name=bad)


def test_only_from_hub_model_takes_hosting_config_name():
    with pytest.raises(ValueError, match="unknown key"):
        C.from_model_package(PKG, hosting_config_name="x")
    with pytest.raises(ValueError, match="unknown key"):
        C.from_bedrock_model("us.amazon.nova-lite-v1:0", hosting_config_name="x")


@pytest.mark.parametrize("bad", ["meta-textgeneration-llama-3-8b", "", None, PKG])
def test_from_hub_model_rejects_bare_jumpstart_ids(bad):
    with pytest.raises(ValueError, match="bare JumpStart ids are rejected"):
        C.from_hub_model(bad)


def test_from_hub_model_needs_literal_bools_and_valid_role_and_instance():
    with pytest.raises(ValueError, match="accept_eula must be a literal bool"):
        C.from_hub_model(HUB, accept_eula="yes")
    with pytest.raises(ValueError, match="cleanup_after_run must be a literal bool"):
        C.from_hub_model(HUB, cleanup_after_run=1)
    with pytest.raises(ValueError, match="IAM role ARN"):
        C.from_hub_model(HUB, model_execution_role="exec")
    with pytest.raises(ValueError, match="ml.\\* type"):
        C.from_hub_model(HUB, instance_type="g5.2xlarge")


def test_from_model_package_validates_and_maps_to_the_deploy_fields():
    cand = C.from_model_package(PKG, instance_type="ml.g5.xlarge", cleanup_after_run=False)
    assert (cand.kind, cand.cleanup_after_run) == ("package", False)
    assert cand.run_fields(role="arn:aws:iam::123456789012:role/r") == {
        "model": PKG,
        "endpoint_name": None,
        "inference_component": None,
        "deploy_instance_type": "ml.g5.xlarge",
        "deploy_role": "arn:aws:iam::123456789012:role/r",
    }
    with pytest.raises(ValueError, match="model package ARN"):
        C.from_model_package(HUB)


def test_from_bedrock_model_takes_ids_and_bedrock_arns_only():
    assert C.from_bedrock_model("us.amazon.nova-lite-v1:0").run_fields() == {
        "model": "us.amazon.nova-lite-v1:0",
        "endpoint_name": None,
        "inference_component": None,
    }
    profile = "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.amazon.nova-lite-v1:0"
    assert C.from_bedrock_model(profile).identifier == profile
    with pytest.raises(ValueError, match="Use from_hub_model"):
        C.from_bedrock_model(HUB)
    with pytest.raises(ValueError, match="needs a model id"):
        C.from_bedrock_model(" ")


def test_from_endpoint_accepts_a_name_an_arn_or_an_endpoint_object():
    arn = "arn:aws:sagemaker:us-west-2:123456789012:endpoint/support-llama-prod"
    for value in ("support-llama-prod", arn, SimpleNamespace(endpoint_name="support-llama-prod")):
        cand = C.from_endpoint(value, inference_component="llama-sft")
        assert cand.run_fields() == {
            "model": "support-llama-prod",
            "endpoint_name": "support-llama-prod",
            "inference_component": "llama-sft",
        }
    with pytest.raises(ValueError, match="endpoint name or ARN"):
        C.from_endpoint("bad name!")
    with pytest.raises(ValueError, match="inference_component must not be empty"):
        C.from_endpoint("ep", inference_component=" ")


def test_constructor_rejects_unknown_kind_and_keys():
    with pytest.raises(ValueError, match="unknown candidate kind"):
        C("other", "x")
    with pytest.raises(ValueError, match="unknown candidate keys"):
        C("bedrock", "x", extra=1)
