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
"""from_model_package (S16): Model + IC endpoint config + Endpoint, one component."""

from __future__ import absolute_import

import json
from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import job_runner, target_deploy
from sagemaker.train.prompt_optimization.context import RunContext

from .not_found import not_found_error
from .test_pipeline_build import _container_flags, _definition, _graph, _orch, _steps
from .test_pipeline_build import _ctx as _build_ctx
from .test_pipeline_build import session  # noqa: F401 -- fixture

ACCOUNT = "000000000000"
PKG = "arn:aws:sagemaker:us-west-2:%s:model-package/support-ft/3" % ACCOUNT
ROLE = "arn:aws:iam::%s:role/model" % ACCOUNT
IC_ARN = "arn:aws:sagemaker:us-west-2:%s:inference-component/po-r1" % ACCOUNT
IMAGE = "763104351884.dkr.ecr.us-west-2.amazonaws.com/djl-inference:0.36.0-lmi24.0.0-cu129"
WEIGHTS = "s3://bucket/out/model/checkpoints/hf_merged/"
CONTAINER = {
    "Image": IMAGE,
    "Mode": "SingleModel",
    "ModelDataSource": {
        "S3DataSource": {"S3Uri": WEIGHTS, "S3DataType": "S3Prefix", "CompressionType": "None"}
    },
    "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "4"},
}
FT_PACKAGE = {
    "InferenceSpecification": {
        "Containers": [
            {
                "BaseModel": {
                    "HubContentName": "huggingface-vlm-qwen3-5-9b",
                    "HubContentVersion": "1.16.0",
                    "RecipeName": "verl-sft-qwen-3-dot-5-9b-lora",
                },
                "IsCheckpoint": False,
            }
        ]
    }
}
OWNED = [{"Key": "apo-skeleton-owned", "Value": "true"}, {"Key": "apo-run-id", "Value": "r1"}]


def _ctx(**kw):
    base = dict(
        project_name="proj",
        model=PKG,
        run_id="r1",
        region="us-west-2",
        account=ACCOUNT,
        role=ROLE,
        deploy_instance_type="ml.g5.12xlarge",
    )
    base.update(kw)
    return RunContext(**base)


def _sm(container=None, package=None):
    """A SageMaker client whose ``describe_model`` returns the resolved Model."""
    sm = mock.MagicMock()
    sm.describe_model.return_value = {
        "Containers": [dict(container or CONTAINER)],
        "ExecutionRoleArn": ROLE,
        "EnableNetworkIsolation": False,
    }
    sm.describe_model_package.return_value = package or FT_PACKAGE
    return sm


def _spec_ctx(builder=None, sm=None, **kw):
    ctx = _ctx(**kw)
    target_deploy.prepare_deploy(
        ctx, model_builder=builder or mock.MagicMock(), sagemaker_client=sm or _sm()
    )
    return ctx


# --- spec -------------------------------------------------------------------- #


def test_a_model_package_needs_a_deploy_unless_an_endpoint_is_given():
    assert target_deploy.needs_deploy(_ctx()) and target_deploy.is_package_deploy(_ctx())
    assert not target_deploy.needs_deploy(_ctx(endpoint_name="theirs"))
    assert not target_deploy.is_package_deploy(_ctx(model="us.amazon.nova-lite-v1:0"))


def test_prepare_resolves_the_package_container_with_model_builder():
    builder, sm = mock.MagicMock(), _sm()
    ctx = _spec_ctx(builder=builder, sm=sm)
    spec = ctx.deploy_spec
    # A throwaway Model resolves the container and is deleted again.
    builder.build.assert_called_once_with(model_name="po-r1-r")
    sm.describe_model.assert_called_once_with(ModelName="po-r1-r")
    sm.delete_model.assert_called_once_with(ModelName="po-r1-r")
    assert spec["kind"] == "model_package" and spec["name"] == "po-r1"
    # Not {"ModelPackageName": arn}: CreateModel refuses unapproved / imageless packages.
    assert spec["primary_container"] == CONTAINER
    assert "ModelPackageName" not in spec["primary_container"]
    assert spec["instance_type"] == "ml.g5.12xlarge" and spec["execution_role_arn"] == ROLE
    assert spec["component"] == {
        "name": "po-r1",
        "copy_count": 1,
        "compute": {"MinMemoryRequiredInMb": 1024, "NumberOfAcceleratorDevicesRequired": 4},
    }


def test_the_instance_type_defaults_to_the_packages_first_realtime_type():
    sm = mock.MagicMock()
    sm.describe_model_package.return_value = {
        "InferenceSpecification": dict(
            FT_PACKAGE["InferenceSpecification"],
            SupportedRealtimeInferenceInstanceTypes=["ml.g5.2xlarge"],
        )
    }
    sm.describe_model.return_value = _sm({"Image": IMAGE}).describe_model.return_value
    ctx = _ctx(deploy_instance_type=None)
    target_deploy.prepare_deploy(ctx, model_builder=mock.MagicMock(), sagemaker_client=sm)
    sm.describe_model_package.assert_called_once_with(ModelPackageName=PKG)
    assert ctx.deploy_spec["instance_type"] == "ml.g5.2xlarge"
    sm.describe_model_package.return_value = FT_PACKAGE
    sm.describe_hub_content.return_value = _hub({})
    with pytest.raises(ValueError, match="lists no realtime instance type"):
        target_deploy.prepare_deploy(
            _ctx(deploy_instance_type=None), model_builder=mock.MagicMock(), sagemaker_client=sm
        )


def _hub(doc):
    return {"HubContentDocument": json.dumps(doc)}


def _hosting(*types, profile="Default"):
    return [{"InstanceType": t, "Profile": profile} for t in types]


def test_a_fine_tuned_package_defaults_to_its_recipes_first_hosting_type():
    sm = _sm(package=FT_PACKAGE)
    sm.describe_hub_content.return_value = _hub(
        {
            "DefaultInferenceInstanceType": "ml.g6.24xlarge",
            "RecipeCollection": [
                {"Name": "other", "HostingConfigs": _hosting("ml.p5.48xlarge")},
                {
                    "Name": "verl-sft-qwen-3-dot-5-9b-lora",
                    "HostingConfigs": [{"InstanceType": "ml.g7.4xlarge"}]
                    + _hosting("ml.g6.12xlarge", "ml.g6e.12xlarge"),
                },
            ],
        }
    )
    ctx = _spec_ctx(sm=sm, deploy_instance_type=None)
    sm.describe_hub_content.assert_called_once_with(
        HubName="SageMakerPublicHub",
        HubContentType="Model",
        HubContentName="huggingface-vlm-qwen3-5-9b",
        HubContentVersion="1.16.0",
    )
    assert ctx.deploy_spec["instance_type"] == "ml.g6.12xlarge"  # Default profile first


def test_recipe_hosting_types_fall_back_to_the_top_level_configs():
    doc = {"HostingConfigs": [{"SupportedInstanceTypes": ["ml.g6e.2xlarge", "ml.g5.2xlarge"]}]}
    assert target_deploy.recipe_hosting_instance_types(doc, "missing") == ["ml.g5.2xlarge"]
    assert target_deploy.recipe_hosting_instance_types({}, "r") == []


def test_without_recipe_hosting_types_the_hub_default_is_used():
    sm = _sm(package=FT_PACKAGE)
    sm.describe_hub_content.return_value = _hub(
        {"DefaultInferenceInstanceType": "ml.g6.24xlarge", "RecipeCollection": []}
    )
    ctx = _spec_ctx(sm=sm, deploy_instance_type=None)
    assert ctx.deploy_spec["instance_type"] == "ml.g6.24xlarge"


def test_no_instance_type_anywhere_is_a_clear_error():
    sm = _sm(package=FT_PACKAGE)
    sm.describe_hub_content.side_effect = RuntimeError("AccessDenied")
    with pytest.raises(ValueError, match="instance_type=") as err:
        _spec_ctx(sm=sm, deploy_instance_type=None)
    assert "[PySDK Error]" in str(err.value)


def test_the_package_deploy_needs_a_role():
    with pytest.raises(ValueError, match="model_execution_role"):
        target_deploy.prepare_deploy(
            _ctx(role=None), model_builder=mock.MagicMock(), sagemaker_client=_sm()
        )


@pytest.mark.parametrize(
    "itype, gpus",
    [
        ("ml.g5.xlarge", 1),
        ("ml.g5.12xlarge", 4),
        ("ml.g6e.48xlarge", 8),
        ("ml.p4d.24xlarge", 8),
        ("ml.m5.xlarge", None),
        ("ml.inf2.xlarge", None),
    ],
)
def test_accelerator_counts(itype, gpus):
    assert target_deploy.accelerator_count(itype) == gpus
    compute = target_deploy.component_compute(itype)
    assert compute.get("NumberOfAcceleratorDevicesRequired") == gpus


def test_the_variant_has_no_model_and_default_routing():
    variant = target_deploy._production_variant(_spec_ctx().deploy_spec)
    assert variant == {
        "VariantName": "AllTraffic",
        "InstanceType": "ml.g5.12xlarge",
        "InitialInstanceCount": 1,
        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
    }


# --- graph ------------------------------------------------------------------- #


def _package_definition(session, **kw):  # noqa: F811
    ctx = _build_ctx(model=PKG, **kw)
    ctx.deploy_spec = target_deploy.package_deploy_spec(ctx, "ml.g5.xlarge", ROLE, CONTAINER)
    return _definition(_orch(), ctx, session)[1]


def test_package_graph_shape_and_the_component_flags(session):  # noqa: F811
    definition = _package_definition(session)
    assert list(_graph(definition)) == [
        "Model",
        "EndpointConfig",
        "Endpoint",
        "Prepare",
        "PromptOptimization",
        "Finalize",
        "EvaluateInitial",
        "EvaluateOptimized",
        "Release",
    ]
    steps = _steps(definition)
    model = steps["Model"]["Arguments"]
    # The resolved container (image + weights + env), not {"ModelPackageName": arn}.
    assert model["PrimaryContainer"] == CONTAINER
    config = steps["EndpointConfig"]["Arguments"]
    assert config["ExecutionRoleArn"] == ROLE
    assert "ModelName" not in config["ProductionVariants"][0]
    flags, values = _container_flags(steps["Prepare"])
    assert flags == ["--in-target-endpoint-name", "--in-target-endpoint-arn",
                     "--in-component-model-name"]  # fmt: skip
    assert values[2] == {"Get": "Steps.Model.ModelName"}
    release = steps["Release"]["Arguments"]["AppSpecification"]["ContainerArguments"]
    assert release[4] == "--in-inference-component-name"
    assert release[5] == {"Std:Join": {"On": "", "Values": ["po-", {"Get": "Parameters.RunId"}]}}
    document = json.dumps(steps["EvaluateOptimized"]["Arguments"])
    assert "InferenceComponentName" in document and "Steps.Endpoint.EndpointArn" in document


def test_hub_graph_gets_no_component_flags(session):  # noqa: F811
    from .test_pipeline_build import HUB, SPEC

    _pipeline, definition = _definition(_orch(), _build_ctx(model=HUB, deploy_spec=dict(SPEC)),
                                        session)  # fmt: skip
    assert "inference-component" not in json.dumps(definition)
    assert "InferenceComponentName" not in json.dumps(definition)


def test_preview_of_a_package_run_uses_a_placeholder_package_spec(session):  # noqa: F811
    orch = _orch()
    ctx = _build_ctx(model=PKG)
    with mock.patch.object(orch, "_pipeline_session", return_value=session):
        rows = orch.preview(ctx)
    assert [r["name"] for r in rows][:3] == ["Model", "EndpointConfig", "Endpoint"]
    assert ctx.deploy_spec is None


# --- Prepare: one component ------------------------------------------------- #


def _ic_client(statuses, exists=False):
    sm = mock.MagicMock()
    answers = [] if not exists else [{"InferenceComponentStatus": statuses.pop(0)}]
    answers += [
        {"InferenceComponentStatus": s, "InferenceComponentArn": IC_ARN, "FailureReason": "oom"}
        for s in statuses
    ]
    sm.describe_inference_component.side_effect = (
        answers if exists else [not_found_error("inference component")] + answers
    )
    return sm


def test_deploy_component_creates_one_and_waits_for_in_service():
    sm = _ic_client(["Creating", "InService"])
    sleeps = []
    name, arn = target_deploy.deploy_component(
        _spec_ctx(), "po-r1", "pipelines-model-x", sagemaker_client=sm, sleep=sleeps.append
    )
    assert (name, arn) == ("po-r1", IC_ARN) and sleeps == [30]
    request = sm.create_inference_component.call_args.kwargs
    assert request["InferenceComponentName"] == "po-r1" and request["EndpointName"] == "po-r1"
    assert request["Specification"]["ModelName"] == "pipelines-model-x"
    assert request["Specification"]["ComputeResourceRequirements"]["MinMemoryRequiredInMb"]
    assert request["RuntimeConfig"] == {"CopyCount": 1}
    assert request["Tags"] == OWNED


def test_deploy_component_reuses_one_already_there():
    sm = _ic_client(["InService", "InService"], exists=True)
    target_deploy.deploy_component(_spec_ctx(), "po-r1", "m", sagemaker_client=sm, sleep=print)
    sm.create_inference_component.assert_not_called()


def test_deploy_component_replaces_a_failed_one():
    sm = mock.MagicMock()
    sm.describe_inference_component.side_effect = [
        {"InferenceComponentStatus": "Failed"},
        not_found_error("inference component"),
        {"InferenceComponentStatus": "InService", "InferenceComponentArn": IC_ARN},
    ]
    target_deploy.deploy_component(_spec_ctx(), "po-r1", "m", sagemaker_client=sm, sleep=print)
    sm.delete_inference_component.assert_called_once_with(InferenceComponentName="po-r1")
    sm.create_inference_component.assert_called_once()


def test_deploy_component_raises_on_failure_and_on_timeout():
    sm = _ic_client(["Failed"])
    with pytest.raises(RuntimeError, match="failed: oom"):
        target_deploy.deploy_component(_spec_ctx(), "po-r1", "m", sagemaker_client=sm, sleep=print)
    sm = _ic_client(["Creating"] * 5)
    now = [0.0]
    with pytest.raises(RuntimeError, match="not InService after 60s"):
        target_deploy.deploy_component(
            _spec_ctx(),
            "po-r1",
            "m",
            sagemaker_client=sm,
            sleep=lambda s: now.__setitem__(0, now[0] + s),
            clock=lambda: now[0],
            timeout_s=60,
        )


def _step_ctx(**kw):
    from .test_pipeline_groups import _config

    spec = target_deploy.package_deploy_spec(_ctx(), "ml.g5.xlarge", ROLE, CONTAINER)
    config = _config(model=PKG, deploy_spec=spec, **kw)
    return job_runner._pipeline_context(config, offline=True)


def test_prep_creates_the_component_and_targets_its_arn(monkeypatch):
    from .test_pipeline_groups import FakeS3

    seen = {}

    def fake_deploy(ctx, endpoint, model_name):
        seen.update(endpoint=endpoint, model=model_name)
        return "po-r1", IC_ARN

    monkeypatch.setattr(target_deploy, "deploy_component", fake_deploy)
    ctx = _step_ctx()
    ctx.offline = False  # the deploy path itself; everything else stays on stubs
    inputs = {"target_endpoint_name": "po-r1", "component_model_name": "pipelines-m"}
    with mock.patch("boto3.client", return_value=FakeS3()):
        state = job_runner.group_prep(ctx, inputs)
    assert seen == {"endpoint": "po-r1", "model": "pipelines-m"}
    assert state["target_identifier"] == IC_ARN
    assert ctx.target_ref.component_name == "po-r1" and ctx.target_ref.owned


def test_prep_offline_names_the_component_without_aws():
    from .test_pipeline_groups import FakeS3

    with mock.patch("boto3.client", return_value=FakeS3()):
        state = job_runner.group_prep(
            _step_ctx(), {"target_endpoint_name": "po-r1", "component_model_name": "m"}
        )
    assert state["target_identifier"] == IC_ARN


def test_prep_needs_the_component_model_name():
    with pytest.raises(ValueError, match="component-model-name"):
        job_runner.group_prep(_step_ctx(), {"target_endpoint_name": "po-r1"})


# --- Release / release(): the component first ---------------------------------- #


def _delete_client(component_gone_after=1):
    sm = mock.MagicMock()
    order = []
    sm.describe_inference_component.side_effect = (
        [{"InferenceComponentArn": IC_ARN}]
        + [{"InferenceComponentArn": IC_ARN}] * (component_gone_after - 1)
        + [not_found_error("inference component")]
    )
    sm.describe_endpoint.return_value = {"EndpointArn": "arn:ep"}
    sm.describe_endpoint_config.return_value = {"EndpointConfigArn": "arn:cfg"}
    sm.describe_model.return_value = {"ModelArn": "arn:model"}
    sm.list_tags.return_value = {"Tags": OWNED}
    for name in ("inference_component", "endpoint", "endpoint_config", "model"):
        getattr(sm, "delete_" + name).side_effect = lambda _n=name, **kw: order.append(_n)
    return sm, order


def test_delete_by_names_deletes_the_component_first_and_waits_for_it():
    sm, order = _delete_client(component_gone_after=3)
    sleeps = []
    result = target_deploy.delete_by_names(
        sm,
        "r1",
        endpoint_name="po-r1",
        config_name="po-r1",
        model_names=["m"],
        component_name="po-r1",
        sleep=sleeps.append,
    )
    assert order == ["inference_component", "endpoint", "endpoint_config", "model"]
    assert sleeps == [10, 10] and result["deleted"][0] == "po-r1"


def test_delete_by_names_leaves_a_component_that_is_not_the_runs():
    sm, order = _delete_client()
    sm.list_tags.return_value = {"Tags": [{"Key": "team", "Value": "x"}]}
    target_deploy.delete_by_names(sm, "r1", component_name="po-r1", sleep=print)
    assert order == []


def test_release_step_passes_the_component():
    sm, order = _delete_client()
    with mock.patch.object(target_deploy, "_wait_component_gone", return_value=True):
        job_runner.group_delete(
            _step_ctx(),
            {"inference_component_name": "po-r1", "endpoint_name": "po-r1", "model_name": []},
            sagemaker_client=sm,
            lambda_client=mock.MagicMock(),
        )
    assert order == ["inference_component", "endpoint"]


def test_the_sweep_deletes_an_owned_component_before_its_endpoint():
    sm, order = _delete_client()
    sm.list_inference_components.return_value = {
        "InferenceComponents": [{"InferenceComponentName": "po-r1"}]
    }
    target_deploy._delete_by_name(sm, "po-r1", run_id="r1")
    assert order[:2] == ["inference_component", "endpoint"]


def test_release_of_a_package_run_names_its_component():
    from sagemaker.train.prompt_optimization.run import PromptOptimizationRun

    run = PromptOptimizationRun(_ctx(), manifest=mock.MagicMock())
    run._orchestrator = mock.MagicMock()
    with (
        mock.patch.object(PromptOptimizationRun, "_pipeline_mode", True),
        mock.patch.object(PromptOptimizationRun, "execution_arn", "arn:exec"),
        mock.patch.object(target_deploy, "delete_by_names") as delete,
    ):
        state = run._orchestrator._run_state.return_value
        state.status.return_value = "Succeeded"
        state.deployed_names.return_value = {"endpoint": "po-r1", "config": "po-r1", "models": []}
        delete.return_value = {"deleted": [], "skipped": []}
        run.release()
    assert delete.call_args.kwargs["component_name"] == "po-r1"


# --- the eval candidate -------------------------------------------------------- #


def test_genai_evaluator_sends_the_component_with_the_endpoint():
    from sagemaker.train.evaluate.genai_evaluator import GenAIEvaluator

    common = dict(
        evaluation_criteria="arn:aws:sagemaker:us-west-2:%s:hub-content/H/JsonDoc/c/1" % ACCOUNT,
        dataset="s3://b/d.jsonl",
        s3_output_path="s3://b/out/",
        role=ROLE,
        region="us-west-2",
        inference_provider="SAGEMAKER",
        accept_eula=True,
    )
    ev = GenAIEvaluator(
        endpoint_arn="arn:aws:sagemaker:us-west-2:%s:endpoint/po-r1" % ACCOUNT,
        inference_component_name="po-r1",
        **common,
    )
    assert ev._model_identity()["InferenceComponentName"] == "po-r1"
    with pytest.raises(ValueError, match="needs 'endpoint_arn'"):
        GenAIEvaluator(model="x", inference_component_name="po-r1", **common)


def test_the_package_builder_is_model_builder_over_the_model_package(monkeypatch):
    import sagemaker.core.resources as resources
    import sagemaker.serve as serve

    package = object()
    got = mock.MagicMock(return_value=package)
    builder_cls = mock.MagicMock()
    monkeypatch.setattr(resources.ModelPackage, "get", got)
    monkeypatch.setattr(serve, "ModelBuilder", builder_cls)
    target_deploy._package_model_builder(_ctx(), "ml.g6.12xlarge", ROLE)
    got.assert_called_once_with(model_package_name=PKG, region="us-west-2")
    builder_cls.assert_called_once_with(
        model=package, role_arn=ROLE, instance_type="ml.g6.12xlarge"
    )


def test_an_instance_with_fewer_gpus_than_the_tensor_parallel_degree_is_rejected():
    sm = _sm()  # resolved container: OPTION_TENSOR_PARALLEL_DEGREE=4
    with pytest.raises(ValueError, match=r"tensor parallel degree 4 .*ml\.g6\.2xlarge has 1"):
        _spec_ctx(sm=sm, deploy_instance_type="ml.g6.2xlarge")
    sm.delete_model.assert_called_once_with(ModelName="po-r1-r")  # nothing left behind
    spec = _spec_ctx(deploy_instance_type="ml.g6.12xlarge").deploy_spec
    assert spec["component"]["compute"]["NumberOfAcceleratorDevicesRequired"] == 4


def test_model_builder_compute_requirements_also_count():
    builder = mock.MagicMock()
    builder._cached_compute_requirements.number_of_accelerator_devices_required = 8
    container = {"Image": IMAGE, "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "max"}}
    assert target_deploy.required_accelerators(container, builder) == 8
    assert target_deploy.required_accelerators(container) is None
    with pytest.raises(ValueError, match="needs 8 GPUs"):
        _spec_ctx(builder=builder, sm=_sm(container), deploy_instance_type="ml.g6e.12xlarge")
    # An instance whose GPU count is unknown here is let through (warned).
    target_deploy.check_accelerators(PKG, "ml.inf2.48xlarge", 8)


# --- submit-side package validation ----------------------------------------- #


def _package(container, **desc):
    return dict(desc, InferenceSpecification={"Containers": [container]})


def _lora(is_checkpoint=None):
    base = {"HubContentName": "huggingface-vlm-qwen3-5-9b", "RecipeName": "verl-sft-lora"}
    container = {"BaseModel": base}
    if is_checkpoint is not None:
        container["IsCheckpoint"] = is_checkpoint
    return _package(container)


@pytest.mark.parametrize("is_checkpoint", [None, True])
def test_a_lora_adapter_package_is_rejected_at_submit(is_checkpoint):
    builder, sm = mock.MagicMock(), _sm(package=_lora(is_checkpoint))
    with pytest.raises(ValueError, match="LoRA adapter checkpoint .*not support that yet"):
        _spec_ctx(builder=builder, sm=sm)
    builder.build.assert_not_called()  # nothing created


def test_a_lora_package_with_merged_weights_is_deployed():
    assert _spec_ctx(sm=_sm(package=_lora(False))).deploy_spec["primary_container"] == CONTAINER


def test_an_approved_package_with_its_own_image_is_named_as_is():
    builder = mock.MagicMock()
    sm = _sm(package=_package({"Image": IMAGE}, ModelApprovalStatus="Approved"))
    spec = _spec_ctx(builder=builder, sm=sm).deploy_spec
    assert spec["primary_container"] == {"ModelPackageName": PKG}
    builder.build.assert_not_called()


@pytest.mark.parametrize(
    "package, match",
    [
        (_package({"Image": IMAGE}, ModelApprovalStatus="PendingManualApproval"), "Approved"),
        (_package({"Image": IMAGE}), "not approved"),
        (_package({}), "neither a container image nor a base model"),
        ({"InferenceSpecification": {}}, "no inference container"),
        (
            {"InferenceSpecification": {"Containers": [FT_PACKAGE["InferenceSpecification"]
                                                       ["Containers"][0]] * 2}},
            "2 inference containers",
        ),
    ],
)  # fmt: skip
def test_an_undeployable_package_is_a_clear_submit_error(package, match):
    with pytest.raises(ValueError, match=match) as err:
        _spec_ctx(sm=_sm(package=package))
    assert str(err.value).startswith("[PySDK Error] model package " + PKG)


def test_a_package_that_cannot_be_described_is_a_clear_error():
    sm = _sm()
    sm.describe_model_package.side_effect = RuntimeError("AccessDenied")
    with pytest.raises(ValueError, match="cannot describe model package .*AccessDenied"):
        _spec_ctx(sm=sm)


def test_a_model_builder_failure_names_the_package():
    builder = mock.MagicMock()
    builder.build.side_effect = ValueError("recipe 'x' does not publish any hosting configs")
    with pytest.raises(ValueError, match="could not resolve a serving container .*recipe 'x'"):
        _spec_ctx(builder=builder)


def test_a_package_run_passes_its_package_arn_as_target_model():
    from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator

    assert PipelineOrchestrator._target_model(_ctx()) == PKG  # never ''
