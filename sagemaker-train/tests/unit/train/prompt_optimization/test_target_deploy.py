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
"""Option A (plan B split): deploy APO's target from a JumpStart model. All offline."""

from __future__ import absolute_import

from unittest import mock

import pytest

from sagemaker.train.prompt_optimization import phases, target_deploy
from sagemaker.train.prompt_optimization.context import RunContext
from sagemaker.train.prompt_optimization.job_mode import RunConfig
from sagemaker.train.prompt_optimization.manifest import RunManifest
from sagemaker.train.prompt_optimization.target import EndpointSource, TargetRef

from .not_found import not_found_error

LONG_AGO = "2026-01-01T00:00:00Z"

HUB_MODEL = (
    "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
    "huggingface-llm-qwen2-5-7b-instruct/1.44.0"
)
ROLE = "arn:aws:iam::111122223333:role/AmazonSageMaker-ExecutionRole"
IMAGE = "763104351884.dkr.ecr.us-west-2.amazonaws.com/djl-inference:lmi"


def _ctx(**over):
    base = dict(
        project_name="p",
        model=HUB_MODEL,
        region="us-west-2",
        account="111122223333",
        role=ROLE,
        run_id="abc123",
        deploy_instance_type="ml.g6e.xlarge",
    )
    base.update(over)
    return RunContext(**base)


def _not_found(*_a, **_k):
    raise not_found_error("model")


def _resolve_client(window="27852"):
    """A SageMaker client that describes the Model build() made."""
    client = mock.MagicMock()
    client.describe_model.return_value = {
        "ModelArn": "arn:aws:sagemaker:us-west-2:111122223333:model/po-abc123-r",
        "ExecutionRoleArn": ROLE,
        "PrimaryContainer": {
            "Image": IMAGE,
            "Environment": {"OPTION_MAX_MODEL_LEN": window} if window else {},
            "ModelDataSource": {
                "S3DataSource": {"S3Uri": "s3://js/qwen/", "S3DataType": "S3Prefix"}
            },
        },
        "EnableNetworkIsolation": True,
    }
    return client


def _builder():
    b = mock.MagicMock()
    b.model_data_download_timeout = 1200
    b.container_startup_health_check_timeout = 1200
    b.volume_size = None
    b.inference_ami_version = None
    return b


def test_parse_hub_model_arn_and_needs_deploy():
    assert target_deploy.parse_hub_model_arn(HUB_MODEL) == (
        "SageMakerPublicHub",
        "huggingface-llm-qwen2-5-7b-instruct",
        "1.44.0",
    )
    assert target_deploy.parse_hub_model_arn("arn:aws:sagemaker:us-west-2:1:endpoint/e") is None
    assert target_deploy.needs_deploy(_ctx())
    assert not target_deploy.needs_deploy(_ctx(endpoint_name="existing"))
    assert not target_deploy.needs_deploy(_ctx(model="us.amazon.nova-micro-v1:0"))


def test_required_context_tokens_follows_what_apo_sends():
    budget = target_deploy.PROMPT_TOKEN_BUDGET
    capped = _ctx(max_tokens=512)
    assert target_deploy.required_context_tokens(capped) == 512 + budget
    no_cap = _ctx(max_tokens=None)
    assert target_deploy.required_context_tokens(no_cap) == 8192 + budget


def test_prepare_deploy_resolves_spec_and_deletes_the_resolution_model():
    ctx, client, builder = _ctx(max_tokens=None), _resolve_client(), _builder()
    spec = target_deploy.prepare_deploy(ctx, model_builder=builder, sagemaker_client=client)
    builder.build.assert_called_once_with(model_name="po-abc123-r")
    client.delete_model.assert_called_once_with(ModelName="po-abc123-r")
    assert spec is ctx.deploy_spec
    assert spec["name"] == "po-abc123"
    assert spec["instance_type"] == "ml.g6e.xlarge"
    assert spec["context_window"] == 27852
    assert spec["primary_container"]["Image"] == IMAGE
    assert spec["enable_network_isolation"] is True
    assert spec["variant"] == {
        "ModelDataDownloadTimeoutInSeconds": 1200,
        "ContainerStartupHealthCheckTimeoutInSeconds": 1200,
    }
    # Idempotent: a resumed launch resolves nothing twice.
    assert target_deploy.prepare_deploy(ctx, model_builder=builder, sagemaker_client=client) is spec
    assert builder.build.call_count == 1


def test_prepare_deploy_rejects_a_small_context_window_before_any_spend():
    # The generate_* config on g6e.xlarge serves 2,275 tokens: too small for APO.
    ctx, client = _ctx(max_tokens=None), _resolve_client(window="2275")
    with pytest.raises(ValueError, match="2275-token context window; APO needs at least 12288"):
        target_deploy.prepare_deploy(ctx, model_builder=_builder(), sagemaker_client=client)
    client.delete_model.assert_called_once_with(ModelName="po-abc123-r")
    assert ctx.deploy_spec is None


def test_prepare_deploy_logs_no_warning_when_no_window_is_declared(caplog):
    # Most hub documents list no window; that alone is not worth a warning.
    ctx, client = _ctx(max_tokens=None), _resolve_client(window=None)
    with caplog.at_level("DEBUG", logger=target_deploy._logger.name):
        spec = target_deploy.prepare_deploy(ctx, model_builder=_builder(), sagemaker_client=client)
    assert spec["context_window"] is None
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("declares no context window" in r.getMessage() for r in caplog.records)


def test_prepare_deploy_is_a_no_op_offline_or_with_an_endpoint():
    builder = _builder()
    assert target_deploy.prepare_deploy(_ctx(offline=True), model_builder=builder) is None
    assert target_deploy.prepare_deploy(_ctx(endpoint_name="e"), model_builder=builder) is None
    builder.build.assert_not_called()


def test_prepare_deploy_needs_a_role():
    with pytest.raises(ValueError, match="deploy_role"):
        target_deploy.prepare_deploy(_ctx(role=None), model_builder=_builder())


# --- hosting_config_name (named JumpStart inference config) ------------------- #


def _js_specs(configs=None, spec_level=None):
    from types import SimpleNamespace

    configs = configs or {"lmi": ["ml.g5.2xlarge"], "sglang": ["ml.g6e.xlarge", "ml.g6e.2xlarge"]}
    return SimpleNamespace(
        inference_configs=SimpleNamespace(
            configs={
                name: SimpleNamespace(
                    resolved_config={
                        "supported_inference_instance_types": types,
                        "default_inference_instance_type": types[0],
                    }
                )
                for name, types in configs.items()
            }
        ),
        default_inference_instance_type="ml.g5.2xlarge",
        supported_inference_instance_types=spec_level,
    )


def test_prepare_deploy_passes_the_named_config_to_the_model_builder():
    ctx = _ctx(deploy_config_name="sglang", max_tokens=None)
    seen = []
    with (
        mock.patch.object(target_deploy, "hosting_specs", return_value=_js_specs()),
        mock.patch(
            "sagemaker.serve.ModelBuilder.from_jumpstart_config", return_value=_builder()
        ) as factory,
    ):
        spec = target_deploy.prepare_deploy(ctx, sagemaker_client=_resolve_client())
        seen.append(factory.call_args.kwargs["jumpstart_config"])
    assert seen[0].inference_config_name == "sglang"
    assert seen[0].model_id == "huggingface-llm-qwen2-5-7b-instruct"
    assert spec["config_name"] == "sglang" and spec["instance_type"] == "ml.g6e.xlarge"


def test_prepare_deploy_without_a_config_name_keeps_the_top_ranked_config():
    ctx = _ctx(max_tokens=None)
    with (
        mock.patch.object(target_deploy, "hosting_specs") as specs,
        mock.patch(
            "sagemaker.serve.ModelBuilder.from_jumpstart_config", return_value=_builder()
        ) as factory,
    ):
        spec = target_deploy.prepare_deploy(ctx, sagemaker_client=_resolve_client())
    specs.assert_not_called()  # nothing to validate
    assert factory.call_args.kwargs["jumpstart_config"].inference_config_name is None
    assert spec["config_name"] is None


def test_prepare_deploy_refuses_an_unknown_config_name_before_building_anything():
    ctx, builder = _ctx(deploy_config_name="nope"), _builder()
    with mock.patch.object(target_deploy, "hosting_specs", return_value=_js_specs()):
        with pytest.raises(ValueError, match=r"no hosting config 'nope'.*lmi, sglang"):
            target_deploy.prepare_deploy(ctx, model_builder=builder)
    builder.build.assert_not_called()
    assert ctx.deploy_spec is None


def test_prepare_deploy_refuses_an_instance_the_named_config_does_not_support():
    ctx = _ctx(deploy_config_name="lmi", deploy_instance_type="ml.g6e.xlarge")
    builder = _builder()
    with mock.patch.object(target_deploy, "hosting_specs", return_value=_js_specs()):
        with pytest.raises(ValueError, match=r"does not support.*ml.g6e.xlarge.*ml.g5.2xlarge"):
            target_deploy.prepare_deploy(ctx, model_builder=builder)
    builder.build.assert_not_called()


def _config_without_instances():
    from types import SimpleNamespace

    specs = _js_specs()
    specs.inference_configs.configs["bare"] = SimpleNamespace(resolved_config={})
    return specs


def test_a_config_listing_no_instances_falls_back_to_the_spec_level_list():
    specs = _config_without_instances()
    specs.supported_inference_instance_types = ["ml.g5.2xlarge"]
    target_deploy.check_hosting_config(specs, "m", "bare", "ml.g5.2xlarge")
    with pytest.raises(ValueError, match=r"does not support.*ml.p5.48xlarge.*ml.g5.2xlarge"):
        target_deploy.check_hosting_config(specs, "m", "bare", "ml.p5.48xlarge")


def test_a_config_and_spec_listing_no_instances_warns_instead_of_passing_silently(caplog):
    with caplog.at_level("WARNING", logger=target_deploy._logger.name):
        target_deploy.check_hosting_config(_config_without_instances(), "m", "bare", "ml.x.y")
    assert any("lists no supported instance types" in r.getMessage() for r in caplog.records)


def test_a_config_that_cannot_be_resolved_is_refused():
    from types import SimpleNamespace

    class Broken:
        @property
        def resolved_config(self):
            raise KeyError("boom")

    specs = SimpleNamespace(
        inference_configs=SimpleNamespace(configs={"bad": Broken()}),
        supported_inference_instance_types=None,
    )
    with pytest.raises(ValueError, match="cannot be resolved"):
        target_deploy.check_hosting_config(specs, "m", "bad", "ml.g5.2xlarge")


def test_an_instance_type_without_a_config_name_checks_nothing():
    ctx = _ctx(max_tokens=None)  # deploy_instance_type=ml.g6e.xlarge, no name
    with mock.patch.object(target_deploy, "hosting_specs") as specs:
        target_deploy.prepare_deploy(
            ctx, model_builder=_builder(), sagemaker_client=_resolve_client()
        )
    specs.assert_not_called()


def test_the_pinned_hub_version_reaches_the_specs_lookup():
    with mock.patch(
        "sagemaker.core.jumpstart.accessors.JumpStartModelsAccessor.get_model_specs",
        return_value=_js_specs(),
    ) as get:
        target_deploy.hosting_specs(HUB_MODEL, "us-west-2")
    get.assert_called_once_with(
        region="us-west-2", model_id="huggingface-llm-qwen2-5-7b-instruct", version="1.44.0"
    )


def test_an_unreadable_spec_lookup_is_a_pysdk_error():
    with mock.patch(
        "sagemaker.core.jumpstart.accessors.JumpStartModelsAccessor.get_model_specs",
        side_effect=KeyError("1.44.0"),
    ):
        with pytest.raises(RuntimeError, match=r"could not read the JumpStart specs"):
            target_deploy.hosting_specs(HUB_MODEL, "us-west-2")


def test_the_named_configs_default_instance_is_used_when_none_is_given():
    with mock.patch(
        "sagemaker.core.jumpstart.accessors.JumpStartModelsAccessor.get_model_specs",
        return_value=_js_specs(),
    ):
        got = target_deploy.default_instance_type("m", "1.0", "sglang", "us-west-2")
        top = target_deploy.default_instance_type("m", "1.0", None, "us-west-2")
    assert got == "ml.g6e.xlarge" and top == "ml.g5.2xlarge"
    ctx = _ctx(deploy_config_name="sglang", deploy_instance_type=None, max_tokens=None)
    with (
        mock.patch.object(target_deploy, "hosting_specs", return_value=_js_specs()),
        mock.patch(
            "sagemaker.core.jumpstart.accessors.JumpStartModelsAccessor.get_model_specs",
            return_value=_js_specs(),
        ),
    ):
        spec = target_deploy.prepare_deploy(
            ctx, model_builder=_builder(), sagemaker_client=_resolve_client()
        )
    assert spec["instance_type"] == "ml.g6e.xlarge"


@pytest.mark.parametrize(
    "key",
    [
        "OPTION_MAX_MODEL_LEN",
        "MAX_TOTAL_TOKENS",
        "SM_SGLANG_CONTEXT_LENGTH",
        "SM_VLLM_MAX_MODEL_LEN",
    ],
)
def test_every_context_env_key_is_read(key):
    assert target_deploy.context_window({key: "4700"}) == 4700
    assert target_deploy.context_window({"UNRELATED": "1"}) is None


def test_the_smallest_declared_context_key_wins_and_bad_values_are_ignored():
    env = {"SM_VLLM_MAX_MODEL_LEN": "100", "OPTION_MAX_MODEL_LEN": "200"}
    assert target_deploy.context_window(env) == 100
    assert target_deploy.context_window({"OPTION_MAX_MODEL_LEN": "x", "MAX_TOTAL_TOKENS": "9"}) == 9
    assert target_deploy.context_window({"OPTION_MAX_MODEL_LEN": "x"}) is None


def test_a_smaller_second_key_is_refused_even_when_the_first_fits():
    client = _resolve_client(window=None)
    client.describe_model.return_value["PrimaryContainer"]["Environment"] = {
        "OPTION_MAX_MODEL_LEN": "222822",
        "SM_VLLM_MAX_MODEL_LEN": "4700",
    }
    with pytest.raises(ValueError, match="4700-token context window"):
        target_deploy.prepare_deploy(
            _ctx(max_tokens=None), model_builder=_builder(), sagemaker_client=client
        )


@pytest.mark.parametrize("key", ["SM_SGLANG_CONTEXT_LENGTH", "SM_VLLM_MAX_MODEL_LEN"])
def test_a_new_context_key_too_small_is_refused_and_one_that_fits_deploys(key):
    small = _resolve_client(window=None)
    small.describe_model.return_value["PrimaryContainer"]["Environment"] = {key: "4700"}
    with pytest.raises(ValueError, match="4700-token context window.*hosting_config_name"):
        target_deploy.prepare_deploy(
            _ctx(max_tokens=None), model_builder=_builder(), sagemaker_client=small
        )
    fits = _resolve_client(window=None)
    fits.describe_model.return_value["PrimaryContainer"]["Environment"] = {key: "222822"}
    ctx = _ctx(max_tokens=None)
    spec = target_deploy.prepare_deploy(ctx, model_builder=_builder(), sagemaker_client=fits)
    assert spec["context_window"] == 222822


def _spec():
    return {
        "name": "po-abc123",
        "instance_type": "ml.g6e.xlarge",
        "execution_role_arn": ROLE,
        "primary_container": {"Image": IMAGE},
        "enable_network_isolation": True,
        "variant": {"ModelDataDownloadTimeoutInSeconds": 1200},
        "context_window": 27852,
    }


def _deploy_client(existing=False):
    sm = mock.MagicMock()
    if not existing:
        sm.describe_model.side_effect = _not_found
        sm.describe_endpoint_config.side_effect = _not_found
        sm.describe_endpoint.side_effect = [
            not_found_error(),
            {"EndpointArn": "arn:aws:sagemaker:us-west-2:111122223333:endpoint/po-abc123"},
        ]
    else:
        sm.describe_endpoint.return_value = {
            "EndpointStatus": "InService",
            "EndpointArn": "arn:aws:sagemaker:us-west-2:111122223333:endpoint/po-abc123",
        }
    return sm


def test_deploy_endpoint_creates_model_config_and_endpoint_with_owned_tags():
    ctx, sm = _ctx(deploy_spec=_spec()), _deploy_client()
    name, arn = target_deploy.deploy_endpoint(ctx, sagemaker_client=sm)
    assert (name, arn.rsplit("/", 1)[1]) == ("po-abc123", "po-abc123")
    tags = [
        {"Key": "apo-skeleton-owned", "Value": "true"},
        {"Key": "apo-run-id", "Value": "abc123"},
    ]
    sm.create_model.assert_called_once_with(
        ModelName=name,
        ExecutionRoleArn=ROLE,
        PrimaryContainer={"Image": IMAGE},
        EnableNetworkIsolation=True,
        Tags=tags,
    )
    variant = sm.create_endpoint_config.call_args.kwargs["ProductionVariants"][0]
    assert variant == {
        "VariantName": "AllTraffic",
        "ModelName": name,
        "InstanceType": "ml.g6e.xlarge",
        "InitialInstanceCount": 1,
        "ModelDataDownloadTimeoutInSeconds": 1200,
    }
    sm.create_endpoint.assert_called_once_with(
        EndpointName=name, EndpointConfigName=name, Tags=tags
    )
    sm.get_waiter.assert_called_once_with("endpoint_in_service")


def test_deploy_endpoint_reuses_what_a_resumed_step_already_made():
    sm = _deploy_client(existing=True)
    target_deploy.deploy_endpoint(_ctx(deploy_spec=_spec()), sagemaker_client=sm)
    sm.create_model.assert_not_called()
    sm.create_endpoint_config.assert_not_called()
    sm.create_endpoint.assert_not_called()


def test_deploy_endpoint_surfaces_the_endpoint_failure_reason():
    sm = _deploy_client(existing=True)
    sm.get_waiter.return_value.wait.side_effect = Exception("Waiter failed")
    sm.describe_endpoint.return_value = {"FailureReason": "InsufficientInstanceCapacity"}
    with pytest.raises(RuntimeError, match="InsufficientInstanceCapacity"):
        target_deploy.deploy_endpoint(_ctx(deploy_spec=_spec()), sagemaker_client=sm)


def _owned_ref(name="po-abc123"):
    return TargetRef(
        identifier="arn:aws:sagemaker:us-west-2:1:endpoint/%s" % name,
        endpoint_name=name,
        owned=True,
        source=EndpointSource.DEPLOYED,
    )


def _owned_sm(run_id="abc123"):
    """A client whose resources all carry this module's owner tags for ``run_id``."""
    sm = mock.MagicMock()
    sm.describe_endpoint.return_value = {"EndpointArn": "arn:endpoint"}
    sm.describe_endpoint_config.return_value = {"EndpointConfigArn": "arn:config"}
    sm.describe_model.return_value = {"ModelArn": "arn:model"}
    sm.list_tags.return_value = {
        "Tags": [
            {"Key": "apo-skeleton-owned", "Value": "true"},
            {"Key": "apo-run-id", "Value": run_id},
        ]
    }
    return sm


def test_delete_deployed_removes_endpoint_config_and_model():
    sm = _owned_sm()
    assert target_deploy.delete_deployed(_ctx(target_ref=_owned_ref()), sagemaker_client=sm)
    sm.delete_endpoint.assert_called_once_with(EndpointName="po-abc123")
    sm.delete_endpoint_config.assert_called_once_with(EndpointConfigName="po-abc123")
    sm.delete_model.assert_called_once_with(ModelName="po-abc123")


def test_delete_deployed_leaves_resources_without_this_runs_tags():
    # A pre-existing endpoint that happens to be named po-<run_id>.
    sm = _owned_sm(run_id="someone-else")
    assert not target_deploy.delete_deployed(_ctx(target_ref=_owned_ref()), sagemaker_client=sm)
    sm.delete_endpoint.assert_not_called()
    sm.delete_endpoint_config.assert_not_called()
    sm.delete_model.assert_not_called()


def test_delete_deployed_sweeps_a_half_made_deployment_from_the_spec():
    sm = _owned_sm()
    sm.describe_endpoint.side_effect = not_found_error()  # the endpoint was never made
    assert target_deploy.delete_deployed(_ctx(deploy_spec=_spec()), sagemaker_client=sm)
    sm.delete_endpoint.assert_not_called()
    sm.delete_model.assert_called_once_with(ModelName="po-abc123")


def test_delete_deployed_never_touches_existing_or_foreign_endpoints():
    sm = mock.MagicMock()
    existing = TargetRef(identifier="x", endpoint_name="qwen2-5-7b-instruct-endpoint")
    assert not target_deploy.delete_deployed(_ctx(target_ref=existing), sagemaker_client=sm)
    foreign = _owned_ref(name="someone-elses-endpoint")
    assert not target_deploy.delete_deployed(_ctx(target_ref=foreign), sagemaker_client=sm)
    sm.delete_endpoint.assert_not_called()


def test_provision_target_offline_records_a_run_owned_endpoint(tmp_path):
    ctx = _ctx(offline=True)
    phases.provision_target(ctx, RunManifest(str(tmp_path / "m.json")))
    assert ctx.target_ref.endpoint_name == "po-abc123"
    assert ctx.target_ref.owned and ctx.target_ref.source == EndpointSource.DEPLOYED


def test_provision_target_deploys_then_preflights(tmp_path):
    probe = mock.MagicMock()
    probe.probe.return_value = mock.MagicMock(
        ok=True, identifier="arn:ep", component_name=None, reason=mock.MagicMock(value="ok")
    )
    ctx = _ctx(deploy_spec=_spec(), target_probe=probe)
    with mock.patch.object(target_deploy, "deploy_endpoint", return_value=("po-abc123", "arn:ep")):
        phases.provision_target(ctx, RunManifest(str(tmp_path / "m.json")))
    assert probe.probe.call_args.kwargs["endpoint_name"] == "po-abc123"
    assert ctx.target_ref.owned and ctx.target_ref.instance_type == "ml.g6e.xlarge"


def test_provision_target_rejects_other_sagemaker_arns_without_an_endpoint(tmp_path):
    ctx = _ctx(model="arn:aws:sagemaker:us-west-2:111122223333:endpoint/x")
    with pytest.raises(ValueError, match="only a JumpStart hub-content Model ARN"):
        phases.provision_target(ctx, RunManifest(str(tmp_path / "m.json")))


def test_run_config_round_trips_the_deploy_fields():
    ctx = _ctx(deploy_spec=_spec(), deploy_config_name="max_context_lowest_cost", deploy_role=ROLE)
    cfg = RunConfig.from_json(RunConfig.from_ctx(ctx, "s3://b/m.json").to_json())
    assert cfg.deploy_spec == _spec()
    assert (cfg.deploy_config_name, cfg.deploy_role) == ("max_context_lowest_cost", ROLE)
    assert cfg.deploy_instance_type == "ml.g6e.xlarge"


def test_the_hosting_config_name_survives_the_run_config_and_a_reload():
    from sagemaker.train.prompt_optimization.run import apply_run_config

    ctx = _ctx(deploy_config_name="sglang", deploy_role=ROLE)
    cfg = RunConfig.from_json(RunConfig.from_ctx(ctx, "s3://b/m.json").to_json())
    assert cfg.deploy_config_name == "sglang"
    reloaded = RunContext(project_name="", model="", run_id="abc123")
    apply_run_config(reloaded, cfg)
    assert reloaded.deploy_config_name == "sglang"


# --- backups (InstancePools) ------------------------------------------------ #


def _client_for(windows_by_name):
    """describe_model returns a container whose env depends on the resolve name."""
    client = mock.MagicMock()

    def describe(ModelName):
        tp, window = windows_by_name(ModelName)
        return {
            "ExecutionRoleArn": ROLE,
            "PrimaryContainer": {
                "Image": IMAGE,
                "Environment": {
                    "OPTION_MAX_MODEL_LEN": window,
                    "OPTION_TENSOR_PARALLEL_DEGREE": tp,
                },
            },
            "EnableNetworkIsolation": True,
        }

    client.describe_model.side_effect = describe
    return client


def test_prepare_deploy_resolves_backups_and_drops_too_small_ones():
    def windows(name):
        if name.endswith("g5-12xlarge"):
            return "4", "15600"  # different container -> its own Model
        if name.endswith("g6e-2xlarge"):
            return "1", "15600"  # same container as the primary -> no override
        if name.endswith("g6-xlarge"):
            return "1", "2275"  # too small -> dropped
        return "1", "15600"

    ctx = _ctx(
        max_tokens=None,
        deploy_fallback_instance_types=["ml.g5.12xlarge", "ml.g6e.2xlarge", "ml.g6.xlarge"],
    )
    spec = target_deploy.prepare_deploy(
        ctx, sagemaker_client=_client_for(windows), builder_factory=lambda itype: _builder()
    )
    assert [f["instance_type"] for f in spec["fallbacks"]] == ["ml.g5.12xlarge", "ml.g6e.2xlarge"]
    g5, g6e = spec["fallbacks"]
    assert g5["model_name"] == "po-abc123-g5-12xlarge"
    assert g5["primary_container"]["Environment"]["OPTION_TENSOR_PARALLEL_DEGREE"] == "4"
    assert g6e["model_name"] is None and g6e["primary_container"] is None
    assert target_deploy.spec_model_names(spec) == [
        "po-abc123",
        "po-abc123-g5-12xlarge",
    ]


def test_prepare_deploy_caps_the_number_of_backups():
    ctx = _ctx(deploy_fallback_instance_types=["ml.a", "ml.b", "ml.c", "ml.d", "ml.e"])
    with pytest.raises(ValueError, match="at most 4"):
        target_deploy.prepare_deploy(
            ctx, model_builder=_builder(), sagemaker_client=_resolve_client()
        )


def _pooled_spec():
    spec = _spec()
    spec["fallbacks"] = [
        {
            "instance_type": "ml.g5.12xlarge",
            "model_name": "po-abc123-g5-12xlarge",
            "primary_container": {
                "Image": IMAGE,
                "Environment": {"OPTION_TENSOR_PARALLEL_DEGREE": "4"},
            },
            "context_window": 15600,
        },
        {
            "instance_type": "ml.g6e.2xlarge",
            "model_name": None,
            "primary_container": None,
            "context_window": 15600,
        },
    ]
    spec["provision_timeout_s"] = 1800
    return spec


def test_production_variant_uses_instance_pools_with_model_overrides():
    variant = target_deploy._production_variant(_pooled_spec())
    assert "InstanceType" not in variant
    assert variant["InstancePools"] == [
        {"InstanceType": "ml.g6e.xlarge", "Priority": 1},
        {
            "InstanceType": "ml.g5.12xlarge",
            "Priority": 2,
            "ModelNameOverride": "po-abc123-g5-12xlarge",
        },
        {"InstanceType": "ml.g6e.2xlarge", "Priority": 3},
    ]
    assert variant["VariantInstanceProvisionTimeoutInSeconds"] == 1800


def test_deploy_endpoint_creates_a_model_per_distinct_backup_container():
    sm = _deploy_client()
    target_deploy.deploy_endpoint(_ctx(deploy_spec=_pooled_spec()), sagemaker_client=sm)
    created = [c.kwargs["ModelName"] for c in sm.create_model.call_args_list]
    assert created == ["po-abc123", "po-abc123-g5-12xlarge"]


def test_deploy_endpoint_replaces_a_failed_endpoint_from_an_earlier_attempt():
    sm = mock.MagicMock()
    sm.describe_endpoint.side_effect = [
        {"EndpointStatus": "Failed"},
        {"EndpointStatus": "InService", "EndpointArn": "arn:ep"},
    ]
    target_deploy.deploy_endpoint(_ctx(deploy_spec=_spec()), sagemaker_client=sm)
    sm.delete_endpoint.assert_called_once_with(EndpointName="po-abc123")
    assert [c.args[0] for c in sm.get_waiter.call_args_list] == [
        "endpoint_deleted",
        "endpoint_in_service",
    ]
    sm.create_endpoint.assert_called_once()


def test_delete_deployed_also_deletes_the_pool_override_models():
    sm = _owned_sm()
    sm.describe_endpoint_config.return_value = {
        "EndpointConfigArn": "arn:config",
        "ProductionVariants": [
            {
                "ModelName": "po-abc123",
                "InstancePools": [
                    {"InstanceType": "ml.g6e.xlarge"},
                    {
                        "InstanceType": "ml.g5.12xlarge",
                        "ModelNameOverride": "po-abc123-g5-12xlarge",
                    },
                ],
            }
        ],
    }
    target_deploy.delete_deployed(_ctx(target_ref=_owned_ref()), sagemaker_client=sm)
    deleted = [c.kwargs["ModelName"] for c in sm.delete_model.call_args_list]
    assert deleted == ["po-abc123", "po-abc123-g5-12xlarge"]


# --- sweep_stale (fix 2) ----------------------------------------------------- #


def _sweep_client(endpoints, tags_by_name):
    sm = mock.MagicMock()
    sm.get_paginator.return_value.paginate.return_value = [
        {
            "Endpoints": [
                {
                    "EndpointName": n,
                    "EndpointStatus": s,
                    "EndpointArn": "arn:aws:sagemaker:us-west-2:1:endpoint/" + n,
                    "LastModifiedTime": LONG_AGO,  # past the sweep's retry window
                }
                for n, s in endpoints
            ]
        }
    ]
    sm.list_tags.side_effect = lambda ResourceArn: {
        "Tags": [
            {"Key": k, "Value": v}
            for k, v in tags_by_name.get(ResourceArn.rsplit("/", 1)[1], {}).items()
        ]
    }
    sm.describe_endpoint.side_effect = lambda EndpointName: {
        "EndpointArn": "arn:aws:sagemaker:us-west-2:1:endpoint/" + EndpointName
    }
    sm.describe_endpoint_config.side_effect = _not_found
    return sm


def test_sweep_stale_deletes_only_run_owned_endpoints_whose_run_is_over():
    owned = lambda run, pipe=None: dict(  # noqa: E731
        {"apo-skeleton-owned": "true", "apo-run-id": run},
        **({"apo-pipeline": pipe} if pipe else {}),
    )
    sm = _sweep_client(
        [
            ("po-po-failed", "Failed"),  # failed, its pipeline is over -> delete
            ("po-po-failed-live", "Failed"),  # failed but its pipeline is running -> keep
            ("po-po-over", "InService"),  # its pipeline is over -> delete
            ("po-po-live", "InService"),  # its pipeline is running -> keep
            ("po-po-unknown", "InService"),  # no pipeline tag -> keep
            ("po-po-creating", "Creating"),  # mid-create -> keep
            ("po-mp-lucas", "InService"),  # not ours (no tags) -> keep
            ("po-abc123", "Failed"),  # this run -> keep
        ],
        {
            "po-po-failed": owned("po-failed", "apo-p-po-over"),
            "po-po-failed-live": owned("po-failed-live", "apo-p-po-live"),
            "po-po-over": owned("po-over", "apo-p-po-over"),
            "po-po-live": owned("po-live", "apo-p-po-live"),
            "po-po-unknown": owned("po-unknown"),
            "po-po-creating": owned("po-creating"),
            "po-abc123": owned("abc123"),
        },
    )

    def active(tags):
        return {"apo-p-po-over": False, "apo-p-po-live": True}.get(tags.get("apo-pipeline"))

    # One pipeline per sweep (S4): the other pipeline's endpoints are not candidates.
    deleted = target_deploy.sweep_stale(
        _ctx(), is_run_active=active, sagemaker_client=sm, pipeline_name="apo-p-po-over"
    )
    assert deleted == ["po-po-failed", "po-po-over"]
    live = target_deploy.sweep_stale(
        _ctx(), is_run_active=active, sagemaker_client=sm, pipeline_name="apo-p-po-live"
    )
    assert live == []
    assert [c.kwargs["EndpointName"] for c in sm.delete_endpoint.call_args_list] == deleted


def test_sweep_stale_never_raises():
    sm = mock.MagicMock()
    sm.get_paginator.side_effect = Exception("AccessDenied")
    assert target_deploy.sweep_stale(_ctx(), sagemaker_client=sm) == []


def test_owned_tags_carry_the_pipeline_name_when_known():
    spec = dict(_spec(), pipeline_name="apo-p-abc123")
    tags = {t["Key"]: t["Value"] for t in target_deploy.owned_tags(_ctx(deploy_spec=spec))}
    assert tags == {
        "apo-skeleton-owned": "true",
        "apo-run-id": "abc123",
        "apo-pipeline": "apo-p-abc123",
    }


# --- not-found detection ------------------------------------------------------ #


def _client_error(code, message):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": message}}, "Describe")


@pytest.mark.parametrize(
    "exc,expected",
    [
        (_client_error("ValidationException", "Could not find endpoint 'x'."), True),
        (_client_error("ResourceNotFound", "no such thing"), True),
        (_client_error("ValidationException", "Value at 'x' failed to satisfy"), False),
        (_client_error("AccessDeniedException", "Could not find permission"), False),
        (Exception("Could not find endpoint"), False),
    ],
)
def test_not_found_needs_the_error_code_and_message(exc, expected):
    assert target_deploy._is_not_found(exc) is expected


def test_pipeline_run_is_active_reads_its_executions():
    from sagemaker.train.prompt_optimization.orchestrator import PipelineOrchestrator

    orch = PipelineOrchestrator(mode="pipeline", pipeline_endpoint_url="https://beta.example")
    client = mock.MagicMock()
    with mock.patch("boto3.client", return_value=client) as make:
        client.list_pipeline_executions.return_value = {
            "PipelineExecutionSummaries": [{"PipelineExecutionStatus": "Stopped"}]
        }
        assert orch._run_is_active({"apo-pipeline": "apo-p-x"}) is False
        client.list_pipeline_executions.return_value = {
            "PipelineExecutionSummaries": [{"PipelineExecutionStatus": "Executing"}]
        }
        assert orch._run_is_active({"apo-pipeline": "apo-p-x"}) is True
    assert make.call_args.kwargs["endpoint_url"] == "https://beta.example"
    assert orch._run_is_active({}) is None


def test_deploy_name_is_po_run_id_without_doubling_the_prefix():
    assert target_deploy.deploy_name("po-20261104-0123abcd") == "po-20261104-0123abcd"
    assert target_deploy.deploy_name("abc123") == "po-abc123"
    assert len(target_deploy.deploy_name("x" * 80)) == 63


def test_sweep_stale_also_finds_legacy_verse_apo_names():
    owned = {"apo-skeleton-owned": "true", "apo-run-id": "po-old", "apo-pipeline": "apo-p-over"}
    sm = _sweep_client(
        [("verse-apo-po-old", "InService"), ("other-po-x", "InService")],
        {"verse-apo-po-old": owned, "other-po-x": owned},
    )
    deleted = target_deploy.sweep_stale(
        _ctx(), is_run_active=lambda tags: False, sagemaker_client=sm, pipeline_name="apo-p-over"
    )
    assert deleted == ["verse-apo-po-old"]
    assert target_deploy.is_deploy_name("verse-apo-x") and target_deploy.is_deploy_name("po-x")
    assert not target_deploy.is_deploy_name("other-po-x")
