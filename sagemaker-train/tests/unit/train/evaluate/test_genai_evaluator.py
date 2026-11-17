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
"""Unit tests for GenAIEvaluator - config contract, submission, polling, scores."""
from __future__ import absolute_import

import datetime
import json
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError
from unittest.mock import MagicMock, patch

from sagemaker.core.workflow.execution_variables import ExecutionVariable, ExecutionVariables
from sagemaker.core.workflow.functions import Join
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import (
    PipelineSession,
    _JobStepArguments,
    _StepArguments,
    retrieve_caller_name,
)
from sagemaker.core.workflow.properties import Properties
from sagemaker.core.workflow.utilities import execute_job_functions
from sagemaker.mlops.workflow._steps_compiler import StepsCompiler
from sagemaker.mlops.workflow.steps import JobStep
from sagemaker.train.evaluate.constants import (
    GENAI_EVALUATION_BETA_ENDPOINT_URL,
    GENAI_EVALUATION_JOB_CATEGORY,
    GENAI_EVALUATION_SCHEMA_VERSION,
    JOB_TERMINAL_STATUSES,
)
from sagemaker.train.evaluate.genai_evaluator import (
    _JOB_NAME_RE,
    _MAX_JOB_NAME_BASE_LENGTH,
    _MAX_JOB_NAME_LENGTH,
    _TRANSIENT_CLIENT_ERROR_CODES,
    GenAIEvaluationExecution,
    GenAIEvaluator,
    _flatten_scores,
    _is_transient_client_error,
)


# --- Constants ---
REGION = "us-west-2"
ROLE = "arn:aws:iam::123456789012:role/test-role"
MODEL = "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
CRITERIA_ARN = (
    "arn:aws:sagemaker:us-west-2:123456789012:hub-content/MyHub/JsonDoc/accuracy-bar/1.0.0"
)
DATASET = "s3://test-bucket/benchmarks/"
OUTPUT = "s3://test-bucket/eval-output/"
JOB_NAME_BASE = "test-genai-eval"
JOB_ARN = "arn:aws:sagemaker:us-west-2:123456789012:job/GenAIEvaluation/test-genai-eval"
SM_BASE_MODEL = "meta-textgeneration-llama-3-2-1b-instruct"
MODEL_PACKAGE_ARN = "arn:aws:sagemaker:us-west-2:123456789012:model-package/my-group/1"
ENDPOINT_ARN = "arn:aws:sagemaker:us-west-2:123456789012:endpoint/my-endpoint"
HUB_MODEL_ARN = (
    "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
    "meta-textgeneration-llama-3-2-1b-instruct"
)
MLFLOW_APP_ARN = "arn:aws:sagemaker:us-west-2:123456789012:mlflow-app/my-tracking-server"
KMS_KEY_ARN = "arn:aws:kms:us-west-2:123456789012:key/12345678-1234-1234-1234-123456789012"
KMS_KEY_ID = "12345678-1234-1234-1234-123456789012"


def _throttle_error():
    """A ClientError wait() should ride out rather than abort on."""
    return ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
        "DescribeJob",
    )


def _access_denied_error():
    """A ClientError wait() must propagate immediately."""
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "nope"}},
        "DescribeJob",
    )


def _make_evaluator(**overrides):
    """Build a valid evaluator, overriding any field."""
    kwargs = dict(
        model=MODEL,
        evaluation_criteria=CRITERIA_ARN,
        dataset=DATASET,
        s3_output_path=OUTPUT,
        accept_eula=True,
        job_name=JOB_NAME_BASE,
        role=ROLE,
        region=REGION,
    )
    kwargs.update(overrides)
    return GenAIEvaluator(**kwargs)


def _make_execution(**overrides):
    """Build an execution bound to a MagicMock SageMaker client."""
    client = overrides.pop("client", MagicMock())
    kwargs = dict(
        job_name=JOB_NAME_BASE,
        job_arn=JOB_ARN,
        s3_output_path=OUTPUT,
        region=REGION,
        client=client,
    )
    kwargs.update(overrides)
    return GenAIEvaluationExecution(**kwargs), client


def _completed_execution(**overrides):
    """An execution already observed as Completed, so scores() is allowed."""
    overrides.setdefault("job_status", "Completed")
    return _make_execution(**overrides)


class TestJobConfigContract:
    """The JobConfigDocument must match the GenAIEvaluation/1.0.0 schema."""

    def test_config_has_the_four_top_level_sections(self):
        config = _make_evaluator().build_config()
        assert set(config) == {
            "EvaluationCandidate",
            "EvaluationMethod",
            "EvaluationDataset",
            "OutputDataConfig",
        }

    def test_inference_provider_is_explicitly_bedrock(self):
        model = _make_evaluator().build_config()["EvaluationCandidate"]["Models"][0]
        assert model["InferenceProvider"] == "BEDROCK"
        assert model["ModelIdentity"] == {"ModelId": MODEL}

    def test_criteria_arn_is_carried_verbatim(self):
        config = _make_evaluator().build_config()
        assert config["EvaluationMethod"] == {"EvaluationCriteria": CRITERIA_ARN}

    def test_dataset_is_an_s3_prefix_source(self):
        dataset = _make_evaluator().build_config()["EvaluationDataset"]
        assert dataset["DataSource"] == {
            "S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": DATASET}
        }

    def test_output_data_config_carries_the_output_prefix(self):
        config = _make_evaluator().build_config()
        assert config["OutputDataConfig"] == {"S3OutputPath": OUTPUT}

    def test_sample_record_count_is_omitted_when_unset(self):
        dataset = _make_evaluator().build_config()["EvaluationDataset"]
        assert "SampleRecordCount" not in dataset

    def test_sample_record_count_is_included_when_set(self):
        dataset = _make_evaluator(sample_record_count=7).build_config()["EvaluationDataset"]
        assert dataset["SampleRecordCount"] == 7

    def test_accept_eula_false_is_carried_through(self):
        config = _make_evaluator(accept_eula=False).build_config()
        assert config["EvaluationCandidate"]["AcceptEula"] is False


class TestValidation:
    """Local validators fail with a plain message instead of a service error."""

    def test_accept_eula_is_required(self):
        with pytest.raises(Exception, match="accept_eula"):
            GenAIEvaluator(
                model=MODEL,
                evaluation_criteria=CRITERIA_ARN,
                dataset=DATASET,
                s3_output_path=OUTPUT,
            )

    @pytest.mark.parametrize("bad", ["True", "false", 1, 0])
    def test_accept_eula_rejects_non_bool(self, bad):
        with pytest.raises(Exception, match="bool literal"):
            _make_evaluator(accept_eula=bad)

    def test_criteria_must_be_a_hub_content_arn(self):
        with pytest.raises(Exception, match="hub-content ARN"):
            _make_evaluator(evaluation_criteria="arn:aws:s3:::bucket/key")

    def test_criteria_must_start_with_arn(self):
        with pytest.raises(Exception, match="hub-content ARN"):
            _make_evaluator(evaluation_criteria="MyHub/hub-content/JsonDoc/bar")

    @pytest.mark.parametrize(
        "accepted",
        [
            # Structural check only: none of these may be rejected client-side,
            # because a newer server schema can legitimately accept them.
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/JsonDoc/bar",
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/JsonDoc/bar/latest",
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/JsonDoc/bar/1",
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/JsonDoc/bar/12345.1.1",
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/NewDocType/bar/1.0.0",
            "arn:aws-cn:sagemaker:cn-north-1:123456789012:hub-content/H/JsonDoc/bar/1.0.0",
        ],
    )
    def test_criteria_validator_does_not_pin_the_server_grammar(self, accepted):
        assert _make_evaluator(evaluation_criteria=accepted).evaluation_criteria == accepted

    def test_dataset_must_be_an_s3_uri(self):
        with pytest.raises(Exception, match="must be an s3:// URI"):
            _make_evaluator(dataset="http://example.com/data")

    def test_output_path_must_be_an_s3_uri(self):
        with pytest.raises(Exception, match="must be an s3:// URI"):
            _make_evaluator(s3_output_path="/local/path")

    @pytest.mark.parametrize("bad", [0, 51, -1])
    def test_sample_record_count_is_bounded_1_to_50(self, bad):
        with pytest.raises(Exception, match="must be 1-50"):
            _make_evaluator(sample_record_count=bad)

    def test_sample_record_count_error_names_the_schema_version(self):
        """The bound is a server constraint, so its error says where it came from."""
        with pytest.raises(Exception, match="schema version 1.0.0"):
            _make_evaluator(sample_record_count=51)

    @pytest.mark.parametrize("good", [1, 25, 50])
    def test_sample_record_count_accepts_the_bounds(self, good):
        assert _make_evaluator(sample_record_count=good).sample_record_count == good

    def test_sample_record_count_accepts_an_explicit_none(self):
        assert _make_evaluator(sample_record_count=None).sample_record_count is None

    def test_empty_model_id_is_rejected(self):
        with pytest.raises(Exception, match="'model' is required"):
            _make_evaluator(model="")

    @pytest.mark.parametrize("bad", ["-leading-dash", "has_underscore"])
    def test_job_name_rejects_names_outside_the_smithy_pattern(self, bad):
        with pytest.raises(Exception, match="job_name"):
            _make_evaluator(job_name=bad)

    def test_job_name_base_must_leave_room_for_the_suffix(self):
        """A base that fits JobName but not JobName-minus-suffix is rejected."""
        too_long = "a" * (_MAX_JOB_NAME_BASE_LENGTH + 1)
        assert len(too_long) <= _MAX_JOB_NAME_LENGTH
        with pytest.raises(Exception, match="job_name"):
            _make_evaluator(job_name=too_long)

    def test_job_name_base_at_the_limit_is_accepted(self):
        at_limit = "a" * _MAX_JOB_NAME_BASE_LENGTH
        assert _make_evaluator(job_name=at_limit).job_name == at_limit

    def test_regional_model_id_warns_but_is_accepted(self, caplog):
        with caplog.at_level("WARNING"):
            evaluator = _make_evaluator(model="anthropic.claude-3-haiku-20240307-v1:0")
        assert evaluator.model == "anthropic.claude-3-haiku-20240307-v1:0"
        assert "cross-region inference profile" in caplog.text

    def test_inference_profile_model_id_does_not_warn(self, caplog):
        with caplog.at_level("WARNING"):
            _make_evaluator(model=MODEL)
        assert "cross-region inference profile" not in caplog.text


class TestJudgeModel:
    """judge_model maps to EvaluationMethod.JudgeModelConfig, and only when set."""

    JUDGE = "us.meta.llama3-3-70b-instruct-v1:0"

    def test_judge_model_is_omitted_when_unset(self):
        method = _make_evaluator().build_config()["EvaluationMethod"]
        assert method == {"EvaluationCriteria": CRITERIA_ARN}

    def test_empty_judge_model_is_treated_as_unset(self):
        method = _make_evaluator(judge_model="").build_config()["EvaluationMethod"]
        assert "JudgeModelConfig" not in method

    def test_judge_model_sets_judge_model_config(self):
        method = _make_evaluator(judge_model=self.JUDGE).build_config()["EvaluationMethod"]
        assert method == {
            "EvaluationCriteria": CRITERIA_ARN,
            "JudgeModelConfig": {"ModelIdentity": {"ModelId": self.JUDGE}},
        }

    def test_judge_model_is_independent_of_the_candidate_provider(self):
        config = _make_evaluator(
            inference_provider="SAGEMAKER", model=None, endpoint_arn=ENDPOINT_ARN,
            judge_model=self.JUDGE,
        ).build_config()
        assert config["EvaluationMethod"]["JudgeModelConfig"]["ModelIdentity"] == {
            "ModelId": self.JUDGE
        }
        assert config["EvaluationCandidate"]["Models"][0]["ModelIdentity"] == {
            "EndpointArn": ENDPOINT_ARN
        }

    def test_submitted_document_carries_the_judge(self, capsys):
        evaluator = _make_evaluator(judge_model=self.JUDGE)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        job_config = json.loads(client.create_job.call_args.kwargs["JobConfigDocument"])
        assert job_config["EvaluationMethod"]["JudgeModelConfig"] == {
            "ModelIdentity": {"ModelId": self.JUDGE}
        }
        assert self.JUDGE in capsys.readouterr().out


class TestJudgeModelInferenceProfile:
    """A bare judge id is sent as its inference profile when Bedrock has one."""

    BARE = "amazon.nova-2-lite-v1:0"
    NO_PROFILE = "mistral.mistral-large-2402-v1:0"

    @staticmethod
    def _bedrock(error_code=None):
        bedrock = MagicMock()
        if error_code:
            bedrock.get_inference_profile.side_effect = ClientError(
                {"Error": {"Code": error_code, "Message": "nope"}}, "GetInferenceProfile"
            )
        else:
            bedrock.get_inference_profile.return_value = {"inferenceProfileId": "x"}
        return bedrock

    @staticmethod
    def _judge_id(evaluator):
        method = evaluator.build_config()["EvaluationMethod"]
        return method["JudgeModelConfig"]["ModelIdentity"]["ModelId"]

    def test_bare_id_resolves_to_regional_profile(self):
        bedrock = self._bedrock()
        with patch(
            "sagemaker.train.evaluate.genai_evaluator._client", return_value=bedrock
        ) as client:
            judge = self._judge_id(_make_evaluator(judge_model=self.BARE))
        assert judge == "us." + self.BARE
        bedrock.get_inference_profile.assert_called_once_with(
            inferenceProfileIdentifier="us." + self.BARE
        )
        # The Bedrock control plane, with no SageMaker endpoint override.
        assert client.call_args.args[:2] == ("bedrock", REGION)

    def test_endpoint_override_is_not_used_for_the_lookup(self):
        bedrock = self._bedrock()
        with patch(
            "sagemaker.train.evaluate.genai_evaluator._client", return_value=bedrock
        ) as client:
            self._judge_id(
                _make_evaluator(
                    judge_model=self.BARE, endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL
                )
            )
        assert GENAI_EVALUATION_BETA_ENDPOINT_URL not in client.call_args.args
        assert "endpoint_url" not in client.call_args.kwargs

    @pytest.mark.parametrize("code", ["ResourceNotFoundException", "ValidationException"])
    def test_model_without_a_profile_is_sent_bare_without_warning(self, code, caplog):
        with patch(
            "sagemaker.train.evaluate.genai_evaluator._client",
            return_value=self._bedrock(code),
        ):
            judge = self._judge_id(_make_evaluator(judge_model=self.NO_PROFILE))
        assert judge == self.NO_PROFILE
        assert "Could not check" not in caplog.text

    def test_lookup_failure_sends_bare_id_and_warns(self, caplog):
        with patch(
            "sagemaker.train.evaluate.genai_evaluator._client",
            return_value=self._bedrock("AccessDeniedException"),
        ):
            judge = self._judge_id(_make_evaluator(judge_model=self.BARE))
        assert judge == self.BARE
        assert "Could not check for an inference profile" in caplog.text

    @pytest.mark.parametrize(
        "error", [NoCredentialsError(), EndpointConnectionError(endpoint_url="https://x")]
    )
    def test_client_side_failure_sends_bare_id_and_warns(self, error, caplog):
        bedrock = MagicMock()
        bedrock.get_inference_profile.side_effect = error
        with patch("sagemaker.train.evaluate.genai_evaluator._client", return_value=bedrock):
            judge = self._judge_id(_make_evaluator(judge_model=self.BARE))
        assert judge == self.BARE
        assert "Could not check for an inference profile" in caplog.text

    @pytest.mark.parametrize(
        "judge",
        [
            "us.amazon.nova-2-lite-v1:0",
            "global.anthropic.claude-haiku-4-5-20251001-v1:0",
            "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.amazon.nova-pro-v1:0",
        ],
    )
    def test_prefixed_or_arn_judge_is_unchanged_without_a_lookup(self, judge):
        with patch("sagemaker.train.evaluate.genai_evaluator._client") as client:
            assert self._judge_id(_make_evaluator(judge_model=judge)) == judge
        client.assert_not_called()

    def test_region_without_a_known_prefix_is_unchanged_without_a_lookup(self):
        with patch("sagemaker.train.evaluate.genai_evaluator._client") as client:
            evaluator = _make_evaluator(judge_model=self.BARE, region="ap-northeast-1")
            assert self._judge_id(evaluator) == self.BARE
        client.assert_not_called()

    def test_lookup_runs_once_across_build_config_calls(self):
        bedrock = self._bedrock()
        with patch("sagemaker.train.evaluate.genai_evaluator._client", return_value=bedrock):
            evaluator = _make_evaluator(judge_model=self.BARE)
            assert self._judge_id(evaluator) == self._judge_id(evaluator) == "us." + self.BARE
        assert bedrock.get_inference_profile.call_count == 1

    def test_submitted_document_carries_the_resolved_judge(self):
        evaluator = _make_evaluator(judge_model=self.BARE)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}
        with patch(
            "sagemaker.train.evaluate.genai_evaluator._client", return_value=self._bedrock()
        ), patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()
        job_config = json.loads(client.create_job.call_args.kwargs["JobConfigDocument"])
        assert job_config["EvaluationMethod"]["JudgeModelConfig"] == {
            "ModelIdentity": {"ModelId": "us." + self.BARE}
        }


class TestInferenceProvider:
    """Each provider/identity form maps to the ModelIdentity the service accepts."""

    @staticmethod
    def _candidate(**overrides):
        config = _make_evaluator(**overrides).build_config()
        return config["EvaluationCandidate"]["Models"][0]

    def test_absent_provider_defaults_to_bedrock(self):
        assert _make_evaluator().inference_provider == "BEDROCK"
        assert self._candidate() == {
            "InferenceProvider": "BEDROCK",
            "ModelIdentity": {"ModelId": MODEL},
        }

    def test_sagemaker_fine_tuned_identity(self):
        candidate = self._candidate(
            inference_provider="SAGEMAKER",
            model=SM_BASE_MODEL,
            input_model_package_arn=MODEL_PACKAGE_ARN,
        )
        assert candidate == {
            "InferenceProvider": "SAGEMAKER",
            "ModelIdentity": {
                "ModelId": SM_BASE_MODEL,
                "InputModelPackageArn": MODEL_PACKAGE_ARN,
            },
        }

    def test_sagemaker_endpoint_identity_carries_only_the_endpoint(self):
        candidate = self._candidate(
            inference_provider="SAGEMAKER", model=None, endpoint_arn=ENDPOINT_ARN
        )
        assert candidate == {
            "InferenceProvider": "SAGEMAKER",
            "ModelIdentity": {"EndpointArn": ENDPOINT_ARN},
        }

    @pytest.mark.parametrize("arn", [HUB_MODEL_ARN, HUB_MODEL_ARN + "/1.2.0"])
    def test_sagemaker_jumpstart_base_identity(self, arn):
        candidate = self._candidate(inference_provider="SAGEMAKER", model=arn)
        assert candidate == {
            "InferenceProvider": "SAGEMAKER",
            "ModelIdentity": {"ModelId": arn},
        }

    @pytest.mark.parametrize(
        "bad",
        [
            MODEL,
            SM_BASE_MODEL,
            # A hub-content ARN of another type is not a model.
            CRITERIA_ARN,
        ],
    )
    def test_sagemaker_base_model_must_be_a_hub_content_model_arn(self, bad):
        with pytest.raises(Exception, match="hub-content Model ARN"):
            _make_evaluator(inference_provider="SAGEMAKER", model=bad)

    def test_sagemaker_with_no_identity_is_rejected(self):
        with pytest.raises(Exception, match="SAGEMAKER candidate needs"):
            _make_evaluator(inference_provider="SAGEMAKER", model=None)

    def test_sagemaker_endpoint_with_model_is_rejected(self):
        with pytest.raises(Exception, match="'endpoint_arn' names a SAGEMAKER candidate"):
            _make_evaluator(
                inference_provider="SAGEMAKER", model=SM_BASE_MODEL, endpoint_arn=ENDPOINT_ARN
            )

    def test_sagemaker_endpoint_with_package_is_rejected(self):
        with pytest.raises(Exception, match="'endpoint_arn' names a SAGEMAKER candidate"):
            _make_evaluator(
                inference_provider="SAGEMAKER",
                model=None,
                endpoint_arn=ENDPOINT_ARN,
                input_model_package_arn=MODEL_PACKAGE_ARN,
            )

    def test_sagemaker_package_without_base_model_is_rejected(self):
        with pytest.raises(Exception, match="requires 'model'"):
            _make_evaluator(
                inference_provider="SAGEMAKER",
                model=None,
                input_model_package_arn=MODEL_PACKAGE_ARN,
            )

    @pytest.mark.parametrize(
        "extra",
        [{"input_model_package_arn": MODEL_PACKAGE_ARN}, {"endpoint_arn": ENDPOINT_ARN}],
    )
    def test_bedrock_rejects_sagemaker_identity_fields(self, extra):
        with pytest.raises(Exception, match="apply only to inference_provider='SAGEMAKER'"):
            _make_evaluator(**extra)

    def test_bedrock_without_model_is_rejected(self):
        with pytest.raises(Exception, match="'model' is required"):
            _make_evaluator(model=None)

    @pytest.mark.parametrize("unserved", ["SAGEMAKER_LEGO", "BEDROCK_MANTLE", "bedrock"])
    def test_unserved_or_unknown_provider_is_rejected(self, unserved):
        with pytest.raises(Exception, match="'inference_provider' must be one of"):
            _make_evaluator(inference_provider=unserved)

    @pytest.mark.parametrize("field", ["input_model_package_arn", "endpoint_arn"])
    def test_identity_fields_must_be_arns(self, field):
        with pytest.raises(Exception, match="'%s' must be an ARN" % field):
            _make_evaluator(inference_provider="SAGEMAKER", **{field: "my-name"})

    def test_sagemaker_base_model_does_not_get_the_bedrock_profile_warning(self, caplog):
        with caplog.at_level("WARNING"):
            _make_evaluator(
                inference_provider="SAGEMAKER",
                model=SM_BASE_MODEL,
                input_model_package_arn=MODEL_PACKAGE_ARN,
            )
        assert "cross-region inference profile" not in caplog.text

    def test_submitted_document_carries_the_sagemaker_identity(self, capsys):
        evaluator = _make_evaluator(
            inference_provider="SAGEMAKER", model=None, endpoint_arn=ENDPOINT_ARN
        )
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        job_config = json.loads(client.create_job.call_args.kwargs["JobConfigDocument"])
        assert job_config["EvaluationCandidate"]["Models"] == [
            {"InferenceProvider": "SAGEMAKER", "ModelIdentity": {"EndpointArn": ENDPOINT_ARN}}
        ]
        banner = capsys.readouterr().out
        assert "SAGEMAKER" in banner
        assert ENDPOINT_ARN in banner


class TestMlflowConfig:
    """OutputDataConfig.MlflowConfig passthrough, per GenAIEvaluation/1.0.0."""

    def test_omitted_by_default(self):
        output = _make_evaluator().build_config()["OutputDataConfig"]
        assert output == {"S3OutputPath": OUTPUT}
        assert "MlflowConfig" not in output

    def test_arn_only_emits_minimal_config(self):
        output = _make_evaluator(mlflow_resource_arn=MLFLOW_APP_ARN).build_config()[
            "OutputDataConfig"
        ]
        assert output["MlflowConfig"] == {"MlflowResourceArn": MLFLOW_APP_ARN}

    def test_experiment_and_prefix_are_passed_through(self):
        output = _make_evaluator(
            mlflow_resource_arn=MLFLOW_APP_ARN,
            mlflow_experiment_name="my_experiment-1",
            mlflow_run_name_prefix="run_prefix-1",
        ).build_config()["OutputDataConfig"]
        assert output["MlflowConfig"] == {
            "MlflowResourceArn": MLFLOW_APP_ARN,
            "MlflowExperimentName": "my_experiment-1",
            "MlflowRunNamePrefix": "run_prefix-1",
        }

    def test_s3_output_path_is_preserved_alongside_mlflow(self):
        output = _make_evaluator(mlflow_resource_arn=MLFLOW_APP_ARN).build_config()[
            "OutputDataConfig"
        ]
        assert output["S3OutputPath"] == OUTPUT

    def test_non_mlflow_app_arn_is_rejected(self):
        with pytest.raises(ValueError, match="mlflow-app ARN"):
            _make_evaluator(mlflow_resource_arn=MODEL_PACKAGE_ARN)

    def test_non_arn_resource_is_rejected(self):
        with pytest.raises(ValueError, match="mlflow_resource_arn"):
            _make_evaluator(mlflow_resource_arn="not-an-arn")

    def test_experiment_name_without_arn_is_rejected(self):
        with pytest.raises(ValueError, match="require 'mlflow_resource_arn'"):
            _make_evaluator(mlflow_experiment_name="my_experiment")

    def test_run_name_prefix_without_arn_is_rejected(self):
        with pytest.raises(ValueError, match="require 'mlflow_resource_arn'"):
            _make_evaluator(mlflow_run_name_prefix="my_prefix")

    def test_experiment_name_with_illegal_characters_is_rejected(self):
        with pytest.raises(ValueError, match="only letters, digits"):
            _make_evaluator(
                mlflow_resource_arn=MLFLOW_APP_ARN,
                mlflow_experiment_name="bad name!",
            )

    def test_run_name_prefix_too_long_is_rejected(self):
        with pytest.raises(ValueError, match="only letters, digits"):
            _make_evaluator(
                mlflow_resource_arn=MLFLOW_APP_ARN,
                mlflow_run_name_prefix="x" * 257,
            )


class TestInferenceParams:
    """Models[].InferenceParams passthrough, per GenAIEvaluation/1.0.0."""

    def _model(self, **overrides):
        return _make_evaluator(**overrides).build_config()["EvaluationCandidate"][
            "Models"
        ][0]

    def test_omitted_by_default(self):
        model = self._model()
        assert "InferenceParams" not in model

    def test_passed_through_when_set(self):
        params = {"temperature": "0.2", "max_tokens": "512", "top_p": "0.9"}
        model = self._model(inference_params=params)
        assert model["InferenceParams"] == params

    def test_emitted_value_is_a_copy(self):
        params = {"temperature": "0.2"}
        model = self._model(inference_params=params)
        model["InferenceParams"]["temperature"] = "mutated"
        # The evaluator must not expose its own field for mutation via the dict.
        assert params["temperature"] == "0.2"

    def test_illegal_param_name_is_rejected(self):
        with pytest.raises(ValueError, match="names allow only letters"):
            _make_evaluator(inference_params={"bad name": "1"})

    def test_non_string_value_is_rejected(self):
        # The field is typed Dict[str, str]; pydantic rejects a non-string
        # value before the custom validator runs.
        with pytest.raises(ValueError, match="valid string"):
            _make_evaluator(inference_params={"temperature": 0.2})

    def test_empty_value_is_rejected(self):
        with pytest.raises(ValueError, match="1 to 256 characters"):
            _make_evaluator(inference_params={"temperature": ""})

    def test_value_too_long_is_rejected(self):
        with pytest.raises(ValueError, match="1 to 256 characters"):
            _make_evaluator(inference_params={"prompt": "x" * 257})

    def test_too_many_entries_is_rejected(self):
        params = {"p%d" % i: "1" for i in range(51)}
        with pytest.raises(ValueError, match="at most 50 entries"):
            _make_evaluator(inference_params=params)


class TestKmsKeyArn:
    """OutputDataConfig.KmsKeyArn passthrough, per GenAIEvaluation/1.0.0."""

    def _output(self, **overrides):
        return _make_evaluator(**overrides).build_config()["OutputDataConfig"]

    def test_omitted_by_default(self):
        output = self._output()
        assert "KmsKeyArn" not in output

    def test_key_arn_is_passed_through(self):
        output = self._output(kms_key_arn=KMS_KEY_ARN)
        assert output["KmsKeyArn"] == KMS_KEY_ARN
        assert output["S3OutputPath"] == OUTPUT

    def test_bare_key_id_is_accepted(self):
        output = self._output(kms_key_arn=KMS_KEY_ID)
        assert output["KmsKeyArn"] == KMS_KEY_ID

    def test_coexists_with_mlflow(self):
        output = self._output(
            kms_key_arn=KMS_KEY_ARN, mlflow_resource_arn=MLFLOW_APP_ARN
        )
        assert output["KmsKeyArn"] == KMS_KEY_ARN
        assert output["MlflowConfig"] == {"MlflowResourceArn": MLFLOW_APP_ARN}

    def test_malformed_value_is_rejected(self):
        with pytest.raises(ValueError, match="must be a KMS key ARN"):
            _make_evaluator(kms_key_arn="not-a-key")

    def test_non_kms_arn_is_rejected(self):
        with pytest.raises(ValueError, match="must be a KMS key ARN"):
            _make_evaluator(kms_key_arn=MODEL_PACKAGE_ARN)


KNOWLEDGE_BASE_ID = "KB12345678"
KNOWLEDGE_BASE_ARN = "arn:aws:bedrock:us-west-2:123456789012:knowledge-base/KB12345678"
RAG_PROMPT_ARN = "arn:aws:bedrock:us-west-2:123456789012:prompt/G6YW8KITTA:3"


def _full_rag_configuration():
    return {
        "Type": "BEDROCK",
        "KnowledgeBaseId": KNOWLEDGE_BASE_ARN,
        "RetrievalConfiguration": {"VectorSearchConfiguration": {"NumberOfResults": 5}},
        "PromptTemplateArn": RAG_PROMPT_ARN,
    }


class TestRagConfiguration:
    """EvaluationCandidate.RagConfiguration passthrough, per GenAIEvaluation/1.0.0."""

    def _candidate(self, **overrides):
        return _make_evaluator(**overrides).build_config()["EvaluationCandidate"]

    def test_is_a_declared_field(self):
        """The model-evaluation skill detects support by this field name."""
        assert "rag_configuration" in GenAIEvaluator.model_fields

    def test_omitted_by_default(self):
        assert set(self._candidate()) == {"AcceptEula", "Models"}

    def test_full_block_lands_on_the_candidate(self):
        config = _make_evaluator(rag_configuration=_full_rag_configuration()).build_config()
        assert config["EvaluationCandidate"]["RagConfiguration"] == _full_rag_configuration()
        assert "RagConfiguration" not in config

    def test_the_rest_of_the_document_is_unchanged(self):
        plain = _make_evaluator().build_config()
        with_rag = _make_evaluator(rag_configuration=_full_rag_configuration()).build_config()
        del with_rag["EvaluationCandidate"]["RagConfiguration"]
        assert with_rag == plain

    def test_minimal_block_gets_no_client_side_defaults(self):
        """Type and NumberOfResults are left to the service's defaults."""
        candidate = self._candidate(rag_configuration={"KnowledgeBaseId": KNOWLEDGE_BASE_ID})
        assert candidate["RagConfiguration"] == {"KnowledgeBaseId": KNOWLEDGE_BASE_ID}

    @pytest.mark.parametrize(
        "accepted",
        [
            {"KnowledgeBaseId": KNOWLEDGE_BASE_ID},
            {"KnowledgeBaseId": KNOWLEDGE_BASE_ARN},
            {
                "KnowledgeBaseId": "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:"
                "knowledge-base/KB12345678"
            },
            {
                "KnowledgeBaseId": "arn:aws-cn:bedrock:cn-north-1:123456789012:"
                "knowledge-base/KB12345678"
            },
            {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "RetrievalConfiguration": {}},
            {
                "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                "RetrievalConfiguration": {"VectorSearchConfiguration": {}},
            },
            {
                "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                "RetrievalConfiguration": {"VectorSearchConfiguration": {"NumberOfResults": 1}},
            },
            {
                "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                "RetrievalConfiguration": {"VectorSearchConfiguration": {"NumberOfResults": 100}},
            },
            {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "PromptTemplateArn": RAG_PROMPT_ARN},
        ],
    )
    def test_schema_valid_blocks_are_accepted(self, accepted):
        assert self._candidate(rag_configuration=accepted)["RagConfiguration"] == accepted

    def test_validated_block_is_a_snapshot_of_the_input(self):
        rag = _full_rag_configuration()
        evaluator = _make_evaluator(rag_configuration=rag)
        rag["RetrievalConfiguration"]["VectorSearchConfiguration"]["NumberOfResults"] = 500
        assert evaluator.build_config()["EvaluationCandidate"]["RagConfiguration"] == (
            _full_rag_configuration()
        )

    @pytest.mark.parametrize(
        "candidate",
        [
            dict(inference_provider="SAGEMAKER", model=None, endpoint_arn=ENDPOINT_ARN),
            dict(
                inference_provider="SAGEMAKER",
                model=SM_BASE_MODEL,
                input_model_package_arn=MODEL_PACKAGE_ARN,
            ),
            dict(judge_model="us.meta.llama3-3-70b-instruct-v1:0"),
        ],
    )
    def test_block_lands_for_every_candidate_type(self, candidate):
        rag = {"KnowledgeBaseId": KNOWLEDGE_BASE_ID}
        assert self._candidate(rag_configuration=rag, **candidate)["RagConfiguration"] == rag

    def test_emitted_block_is_a_copy(self):
        rag = _full_rag_configuration()
        evaluator = _make_evaluator(rag_configuration=rag)
        emitted = evaluator.build_config()["EvaluationCandidate"]["RagConfiguration"]
        emitted["RetrievalConfiguration"]["VectorSearchConfiguration"]["NumberOfResults"] = 99
        assert evaluator.build_config()["EvaluationCandidate"]["RagConfiguration"] == (
            _full_rag_configuration()
        )

    @pytest.mark.parametrize(
        "rag, message",
        [
            ({}, "KnowledgeBaseId' is required"),
            ({"KnowledgeBaseId": "KB123"}, "10-character"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID + "X"}, "10-character"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID + "\n"}, "10-character"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ARN + "/extra"}, "10-character"),
            ({"KnowledgeBaseId": MODEL_PACKAGE_ARN}, "10-character"),
            ({"KnowledgeBaseId": 1234567890}, "10-character"),
            ({"KnowledgeBaseArn": KNOWLEDGE_BASE_ARN}, "unknown keys 'KnowledgeBaseArn'"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "Type": "OPENSEARCH"}, "Type' must be"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "Type": "bedrock"}, "Type' must be"),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "Type": None}, "Type' must be"),
            (
                {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "RetrievalConfiguration": []},
                "RetrievalConfiguration' must be a dict",
            ),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "RetrievalConfiguration": {"OverrideSearchType": "HYBRID"},
                },
                "unknown keys 'OverrideSearchType'",
            ),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "RetrievalConfiguration": {
                        "VectorSearchConfiguration": {"NumberOfResults": 5, "Filter": {}}
                    },
                },
                "unknown keys 'Filter'",
            ),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "RetrievalConfiguration": {"VectorSearchConfiguration": "5"},
                },
                "VectorSearchConfiguration' must be a dict",
            ),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "PromptTemplateArn": "arn:aws:bedrock:us-west-2:123456789012:prompt/G6YW8KITTA",
                },
                "numbered version",
            ),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "PromptTemplateArn": "arn:aws:bedrock:us-west-2:123456789012:"
                    "prompt/G6YW8KITTA:DRAFT",
                },
                "numbered version",
            ),
            (
                {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "PromptTemplateArn": RAG_PROMPT_ARN + "\n"},
                "numbered version",
            ),
            (
                {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "PromptTemplateArn": "{{prompt}}"},
                "numbered version",
            ),
            ({"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "PromptTemplateArn": 123}, "numbered version"),
            (
                {
                    "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
                    "PromptTemplateArn": RAG_PROMPT_ARN + "1" * 3000,
                },
                "numbered version",
            ),
            ({"KnowledgeBaseId": "K" * 200}, "10-character"),
            (
                {"KnowledgeBaseId": KNOWLEDGE_BASE_ID, "PromptTemplate": "{{prompt}}"},
                "unknown keys 'PromptTemplate'",
            ),
        ],
    )
    def test_schema_invalid_blocks_are_rejected(self, rag, message):
        with pytest.raises(ValueError, match=r"\[PySDK Error\]") as excinfo:
            _make_evaluator(rag_configuration=rag)
        assert message in str(excinfo.value)

    @pytest.mark.parametrize("bad", [0, 101, -1, 5.0, "5", True, None])
    def test_number_of_results_out_of_range_or_not_an_integer_is_rejected(self, bad):
        rag = {
            "KnowledgeBaseId": KNOWLEDGE_BASE_ID,
            "RetrievalConfiguration": {"VectorSearchConfiguration": {"NumberOfResults": bad}},
        }
        with pytest.raises(ValueError, match="integer from 1 to 100"):
            _make_evaluator(rag_configuration=rag)

    def test_non_dict_is_rejected(self):
        with pytest.raises(ValueError, match="valid dictionary"):
            _make_evaluator(rag_configuration="KB12345678")

    def test_banner_survives_an_unvalidated_assignment(self, capsys):
        """Assignment skips the validator; the banner must not fail after CreateJob."""
        evaluator = _make_evaluator()
        evaluator.rag_configuration = {"RetrievalConfiguration": None}
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        assert execution.job_arn == JOB_ARN
        assert "Knowledge base : -" in capsys.readouterr().out

    def test_block_reaches_the_create_job_document(self):
        evaluator = _make_evaluator(rag_configuration=_full_rag_configuration())
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        document = json.loads(client.create_job.call_args.kwargs["JobConfigDocument"])
        assert document["EvaluationCandidate"]["RagConfiguration"] == _full_rag_configuration()

    def test_banner_shows_the_retrieval_settings(self, capsys):
        evaluator = _make_evaluator(rag_configuration=_full_rag_configuration())
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        out = capsys.readouterr().out
        assert "Knowledge base : %s" % KNOWLEDGE_BASE_ARN in out
        assert "Results/row    : 5" in out
        assert "RAG template   : %s" % RAG_PROMPT_ARN in out

    def test_banner_names_the_service_defaults(self, capsys):
        evaluator = _make_evaluator(rag_configuration={"KnowledgeBaseId": KNOWLEDGE_BASE_ID})
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        out = capsys.readouterr().out
        assert "Results/row    : service default" in out
        assert "RAG template   : service default" in out

    def test_banner_omits_retrieval_without_rag(self, capsys):
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            _make_evaluator().evaluate()

        assert "Knowledge base" not in capsys.readouterr().out

    def test_block_survives_pipeline_capture(self):
        session = PipelineSession()
        session.sagemaker_client = MagicMock()
        session.sagemaker_config = {}
        evaluator = _make_evaluator(
            sagemaker_session=session, rag_configuration=_full_rag_configuration()
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        document = session.context.args["JobConfigDocument"]
        assert document["EvaluationCandidate"]["RagConfiguration"] == _full_rag_configuration()


class TestSubmission:
    """evaluate() must send the CreateJob envelope the unified API expects."""

    def test_create_job_request_shape(self):
        evaluator = _make_evaluator(sample_record_count=5)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        kwargs = client.create_job.call_args.kwargs
        assert kwargs["JobName"].startswith(JOB_NAME_BASE + "-")
        assert kwargs["RoleArn"] == ROLE
        assert kwargs["JobCategory"] == GENAI_EVALUATION_JOB_CATEGORY
        assert kwargs["JobConfigSchemaVersion"] == GENAI_EVALUATION_SCHEMA_VERSION
        job_config = json.loads(kwargs["JobConfigDocument"])
        expected_config = evaluator.build_config()
        expected_output = OUTPUT + kwargs["JobName"] + "/"
        expected_config["OutputDataConfig"]["S3OutputPath"] = expected_output
        assert job_config == expected_config
        assert execution.job_arn == JOB_ARN
        assert execution.s3_output_path == expected_output
        assert execution.job_name == kwargs["JobName"]

    def test_each_evaluate_call_mints_a_fresh_job_name(self):
        """A retry must not reuse the JobName the previous call submitted."""
        evaluator = _make_evaluator()
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            first = evaluator.evaluate()
            second = evaluator.evaluate()

        assert first.job_name != second.job_name
        submitted = [c.kwargs["JobName"] for c in client.create_job.call_args_list]
        assert submitted == [first.job_name, second.job_name]

    def test_minted_job_name_respects_the_smithy_constraint(self):
        evaluator = _make_evaluator(job_name="a" * _MAX_JOB_NAME_BASE_LENGTH)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        assert len(execution.job_name) <= _MAX_JOB_NAME_LENGTH
        assert _JOB_NAME_RE.match(execution.job_name)

    def test_default_job_name_base_is_used_when_omitted(self):
        evaluator = _make_evaluator(job_name=None)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        assert execution.job_name.startswith("genai-eval-")

    def test_job_config_document_is_a_json_string(self):
        evaluator = _make_evaluator()
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        assert isinstance(client.create_job.call_args.kwargs["JobConfigDocument"], str)

    def test_tags_are_omitted_when_unset(self):
        evaluator = _make_evaluator()
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        assert "Tags" not in client.create_job.call_args.kwargs

    def test_tags_are_forwarded_when_set(self):
        tags = [{"Key": "team", "Value": "eval"}]
        evaluator = _make_evaluator(tags=tags)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        assert client.create_job.call_args.kwargs["Tags"] == tags

    def test_role_is_derived_from_the_session_when_omitted(self):
        session = MagicMock()
        session.sagemaker_config = None  # Prevent config validation issues
        session.get_caller_identity_arn.return_value = ROLE
        evaluator = _make_evaluator(role=None, sagemaker_session=session)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        assert client.create_job.call_args.kwargs["RoleArn"] == ROLE

    def test_default_session_derives_role_for_documented_happy_path(self):
        boto_session = MagicMock()
        client = boto_session.client.return_value
        client.create_job.return_value = {"JobArn": JOB_ARN}
        default_session = MagicMock()
        default_session.sagemaker_config = None
        default_session.boto_session = boto_session
        default_session.sagemaker_client = client
        default_session.get_caller_identity_arn.return_value = ROLE

        with patch("boto3.Session", return_value=boto_session), patch(
            "sagemaker.core.helper.session_helper.Session", return_value=default_session
        ):
            evaluator = GenAIEvaluator(
                model=MODEL,
                evaluation_criteria=CRITERIA_ARN,
                dataset=DATASET,
                s3_output_path=OUTPUT,
                accept_eula=True,
                region=REGION,
            )
            execution = evaluator.evaluate()

        assert evaluator.sagemaker_session is default_session
        assert client.create_job.call_args.kwargs["RoleArn"] == ROLE
        assert execution.job_arn == JOB_ARN

    def test_role_derivation_failure_still_raises_pysdk_error(self):
        evaluator = _make_evaluator(role=None, sagemaker_session=object())
        with pytest.raises(ValueError, match=r"\[PySDK Error\].*'role'"):
            evaluator.evaluate()


class TestEndpointOverride:
    """The endpoint is parameterizable without costing the session's identity."""

    @staticmethod
    def _session():
        """A session whose boto3 session carries distinct credentials and config."""
        session = MagicMock()
        session.sagemaker_config = None
        return session

    def test_endpoint_override_client_comes_from_the_callers_session(self):
        """Regression: an endpoint override must not fall back to global boto3.

        A process-global ``boto3.client`` drops the session's credentials (an
        assumed role) and its botocore config, so a beta call gets signed by the
        wrong account. Fails on any implementation that builds the override
        client outside the caller's session.
        """
        session = self._session()
        evaluator = _make_evaluator(
            sagemaker_session=session, endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL
        )

        with patch("boto3.client") as mock_global_client:
            client = evaluator._resolve_client(REGION)

        mock_global_client.assert_not_called()
        session.boto_session.client.assert_called_once_with(
            "sagemaker",
            region_name=REGION,
            endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL,
        )
        assert client is session.boto_session.client.return_value

    def test_endpoint_override_passes_the_constant_it_was_given(self):
        """Asserts the constant is USED, not what its hostname happens to be."""
        session = self._session()
        evaluator = _make_evaluator(
            sagemaker_session=session, endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL
        )
        evaluator._resolve_client(REGION)

        assert (
            session.boto_session.client.call_args.kwargs["endpoint_url"]
            is GENAI_EVALUATION_BETA_ENDPOINT_URL
        )

    def test_submitted_job_uses_the_session_derived_override_client(self):
        """End to end: create_job lands on the session's client, not a global one."""
        session = self._session()
        session_client = session.boto_session.client.return_value
        session_client.create_job.return_value = {"JobArn": JOB_ARN}
        evaluator = _make_evaluator(
            sagemaker_session=session, endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL
        )

        with patch("boto3.client") as mock_global_client:
            evaluator.evaluate()

        mock_global_client.assert_not_called()
        session_client.create_job.assert_called_once()

    def test_execution_inherits_the_session_for_later_describes(self):
        """wait()/scores() after evaluate() must keep using the caller's session."""
        session = self._session()
        session_client = session.boto_session.client.return_value
        session_client.create_job.return_value = {"JobArn": JOB_ARN}
        evaluator = _make_evaluator(
            sagemaker_session=session, endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL
        )

        execution = evaluator.evaluate()

        assert execution._boto_session is session.boto_session

    def test_scores_reads_s3_through_the_callers_session(self):
        session_boto = MagicMock()
        execution, _ = _completed_execution(boto_session=session_boto)
        s3 = session_boto.client.return_value
        s3.get_paginator.return_value.paginate.return_value = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/run-1/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 6, 1),
                    }
                ]
            }
        ]
        s3.get_object.return_value = {
            "Body": MagicMock(read=lambda: json.dumps({"mmlu": {"accuracy": 1.0}}).encode())
        }

        with patch("boto3.client") as mock_global_client:
            execution.scores()

        mock_global_client.assert_not_called()
        session_boto.client.assert_called_once_with("s3", region_name=REGION)

    @patch("boto3.client")
    def test_no_endpoint_url_reuses_the_default_session_client(self, mock_boto3_client):
        """Omitting endpoint_url keeps the default session's client intact."""
        evaluator = _make_evaluator()

        assert evaluator._resolve_client(REGION) is evaluator.sagemaker_session.sagemaker_client
        mock_boto3_client.assert_not_called()

    def test_session_client_is_reused_when_no_endpoint_url(self):
        session = self._session()
        evaluator = _make_evaluator(sagemaker_session=session)
        assert evaluator._resolve_client(REGION) is session.sagemaker_client

    def test_default_session_falls_back_to_us_west_2(self):
        with patch.dict("os.environ", {}, clear=True), patch("boto3.Session") as boto_session, patch(
            "sagemaker.core.helper.session_helper.Session"
        ) as session_cls:
            session = session_cls.return_value
            session.sagemaker_config = None
            session.boto_region_name = "us-west-2"
            evaluator = _make_evaluator(region=None)

        boto_session.assert_called_once_with(region_name="us-west-2")
        assert evaluator._resolve_region() == "us-west-2"

    def test_region_is_derived_from_the_session_when_omitted(self):
        session = MagicMock()
        session.boto_region_name = "eu-west-1"
        evaluator = _make_evaluator(region=None, sagemaker_session=session)

        assert evaluator._resolve_region() == "eu-west-1"

    def test_region_comes_from_default_session_when_field_is_omitted(self):
        assert _make_evaluator(region=None)._resolve_region() == "us-west-2"

    @patch("boto3.client")
    def test_execution_builds_its_own_client_when_none_was_injected(self, mock_boto3_client):
        execution = GenAIEvaluationExecution(
            job_name=JOB_NAME_BASE,
            region=REGION,
            endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL,
        )
        client = execution._sm_client

        assert client is mock_boto3_client.return_value
        mock_boto3_client.assert_called_once_with(
            "sagemaker",
            region_name=REGION,
            endpoint_url=GENAI_EVALUATION_BETA_ENDPOINT_URL,
        )
        # Cached: a second read does not build a second client.
        assert execution._sm_client is client
        assert mock_boto3_client.call_count == 1


class TestPolling:
    """wait() polls DescribeJob to a terminal status of THIS API's vocabulary."""

    def test_terminal_statuses_are_the_job_api_vocabulary(self):
        assert JOB_TERMINAL_STATUSES == {"Completed", "Failed", "Stopped", "DeleteFailed"}

    def test_succeeded_is_not_terminal(self):
        """'Succeeded' is Pipelines vocabulary; treating it as terminal hangs."""
        assert "Succeeded" not in JOB_TERMINAL_STATUSES

    def test_wait_polls_until_completed(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = [
            {"JobStatus": "InProgress", "SecondaryStatus": "Starting"},
            {"JobStatus": "InProgress", "SecondaryStatus": "Executing"},
            {"JobStatus": "Completed", "SecondaryStatus": "Completed"},
        ]

        with patch("time.sleep") as mock_sleep:
            result = execution.wait(poll_seconds=1)

        assert result is execution
        assert execution.job_status == "Completed"
        assert client.describe_job.call_count == 3
        assert mock_sleep.call_count == 2

    def test_wait_describes_with_job_name_and_category(self):
        execution, client = _make_execution()
        client.describe_job.return_value = {"JobStatus": "Completed"}

        execution.wait(poll_seconds=1)

        client.describe_job.assert_called_with(
            JobName=JOB_NAME_BASE, JobCategory=GENAI_EVALUATION_JOB_CATEGORY
        )

    def test_wait_raises_with_the_failure_reason(self):
        execution, client = _make_execution()
        client.describe_job.return_value = {
            "JobStatus": "Failed",
            "FailureReason": "AlgorithmError: benchmark task file not found",
        }

        with pytest.raises(RuntimeError, match="benchmark task file not found"):
            execution.wait(poll_seconds=1)
        assert execution.job_status == "Failed"

    def test_wait_falls_back_to_the_internal_failure_reason(self):
        execution, client = _make_execution()
        client.describe_job.return_value = {
            "JobStatus": "Failed",
            "InternalFailureReason": "KMS decrypt denied",
        }

        with pytest.raises(RuntimeError, match="KMS decrypt denied"):
            execution.wait(poll_seconds=1)

    def test_wait_reports_a_terminal_failure_with_no_reason(self):
        execution, client = _make_execution()
        client.describe_job.return_value = {"JobStatus": "Stopped"}

        with pytest.raises(RuntimeError, match="no reason given"):
            execution.wait(poll_seconds=1)

    @pytest.mark.parametrize("status", ["Failed", "Stopped", "DeleteFailed"])
    def test_every_non_completed_terminal_status_raises(self, status):
        execution, client = _make_execution()
        client.describe_job.return_value = {"JobStatus": status}

        with pytest.raises(RuntimeError, match=status):
            execution.wait(poll_seconds=1)

    def test_wait_times_out_while_still_in_progress(self):
        execution, client = _make_execution()
        client.describe_job.return_value = {"JobStatus": "InProgress"}

        with patch("time.sleep"):
            with pytest.raises(TimeoutError, match="still InProgress"):
                execution.wait(poll_seconds=1, timeout_seconds=-1)

    def test_refresh_records_the_arn_and_statuses(self):
        execution, client = _make_execution(job_arn=None)
        client.describe_job.return_value = {
            "JobArn": JOB_ARN,
            "JobStatus": "InProgress",
            "SecondaryStatus": "Executing",
        }

        execution.refresh()

        assert execution.job_arn == JOB_ARN
        assert execution.job_status == "InProgress"
        assert execution.secondary_status == "Executing"
        assert execution.is_terminal is False

    def test_stop_calls_stop_job(self):
        execution, client = _make_execution()
        execution.stop()
        client.stop_job.assert_called_once_with(
            JobName=JOB_NAME_BASE, JobCategory=GENAI_EVALUATION_JOB_CATEGORY
        )


class TestTransientTolerance:
    """wait() rides out a recoverable DescribeJob failure, per the branch precedent."""

    def test_one_throttle_does_not_abort_the_evaluation(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = [
            _throttle_error(),
            {"JobStatus": "Completed"},
        ]

        with patch("time.sleep"):
            result = execution.wait(poll_seconds=1)

        assert result.job_status == "Completed"
        assert client.describe_job.call_count == 2

    def test_two_throttles_then_success_still_completes(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = [
            _throttle_error(),
            _throttle_error(),
            {"JobStatus": "Completed"},
        ]

        with patch("time.sleep"):
            assert execution.wait(poll_seconds=1) is execution

    def test_three_consecutive_throttles_propagate(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = [_throttle_error()] * 3

        with patch("time.sleep"):
            with pytest.raises(ClientError, match="ThrottlingException"):
                execution.wait(poll_seconds=1)

    def test_the_strike_counter_resets_after_a_good_describe(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = [
            _throttle_error(),
            _throttle_error(),
            {"JobStatus": "InProgress"},
            _throttle_error(),
            _throttle_error(),
            {"JobStatus": "Completed"},
        ]

        with patch("time.sleep"):
            assert execution.wait(poll_seconds=1) is execution
        assert client.describe_job.call_count == 6

    def test_a_5xx_counts_as_transient(self):
        execution, client = _make_execution()
        error = ClientError(
            {"Error": {"Code": "SomethingElse"}, "ResponseMetadata": {"HTTPStatusCode": 503}},
            "DescribeJob",
        )
        client.describe_job.side_effect = [error, {"JobStatus": "Completed"}]

        with patch("time.sleep"):
            assert execution.wait(poll_seconds=1) is execution

    def test_a_non_transient_error_propagates_immediately(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = _access_denied_error()

        with patch("time.sleep"):
            with pytest.raises(ClientError, match="AccessDeniedException"):
                execution.wait(poll_seconds=1)
        assert client.describe_job.call_count == 1

    def test_an_unparseable_status_is_not_treated_as_transient(self):
        """An unusable HTTPStatusCode tells us nothing, so it is not retryable.

        Asserted on the classifier directly: routing it through wait() would
        instead exercise a swallow-the-error bug in sagemaker-core's telemetry
        decorator (_classify_error compares a string status numerically).
        """
        error = ClientError(
            {"Error": {"Code": "Weird"}, "ResponseMetadata": {"HTTPStatusCode": "not-a-number"}},
            "DescribeJob",
        )
        assert _is_transient_client_error(error) is False

    def test_a_missing_status_is_not_treated_as_transient(self):
        assert _is_transient_client_error(_access_denied_error()) is False

    def test_the_throttle_codes_are_all_classified_as_transient(self):
        for code in _TRANSIENT_CLIENT_ERROR_CODES:
            error = ClientError({"Error": {"Code": code}}, "DescribeJob")
            assert _is_transient_client_error(error) is True, code

    def test_timeout_while_only_transient_failures_arrive(self):
        execution, client = _make_execution()
        client.describe_job.side_effect = _throttle_error()

        with patch("time.sleep"):
            with pytest.raises(TimeoutError, match="unobserved"):
                execution.wait(poll_seconds=1, timeout_seconds=-1)


class TestScoreRetrieval:
    """scores() reads the newest run-*/eval_results/_scores.json under the output."""

    @staticmethod
    def _s3_mock(pages, body):
        s3 = MagicMock()
        s3.get_paginator.return_value.paginate.return_value = pages
        s3.get_object.return_value = {"Body": MagicMock(read=lambda: body)}
        return s3

    def test_each_execution_reads_only_its_job_scoped_scores(self):
        session = MagicMock()
        session.sagemaker_config = None
        evaluator = _make_evaluator(sagemaker_session=session)
        client = MagicMock()
        client.create_job.side_effect = [
            {"JobArn": JOB_ARN + "/job-a"},
            {"JobArn": JOB_ARN + "/job-b"},
        ]
        with patch.object(
            GenAIEvaluator, "_mint_job_name", side_effect=["job-a", "job-b"]
        ), patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            first = evaluator.evaluate()
            second = evaluator.evaluate()
        first.job_status = "Completed"
        second.job_status = "Completed"

        old = datetime.datetime(2026, 1, 1)
        new = datetime.datetime(2026, 6, 1)
        objects_by_prefix = {
            "eval-output/": [
                {
                    "Key": "eval-output/run-job-a/eval_results/_scores.json",
                    "LastModified": old,
                },
                {
                    "Key": "eval-output/run-job-b/eval_results/_scores.json",
                    "LastModified": new,
                },
            ],
            "eval-output/job-a/": [
                {
                    "Key": "eval-output/job-a/run-1/eval_results/_scores.json",
                    "LastModified": old,
                }
            ],
            "eval-output/job-b/": [
                {
                    "Key": "eval-output/job-b/run-1/eval_results/_scores.json",
                    "LastModified": new,
                }
            ],
        }
        scores_by_key = {
            "eval-output/run-job-a/eval_results/_scores.json": 0.1,
            "eval-output/run-job-b/eval_results/_scores.json": 0.9,
            "eval-output/job-a/run-1/eval_results/_scores.json": 0.1,
            "eval-output/job-b/run-1/eval_results/_scores.json": 0.9,
        }
        s3 = MagicMock()
        paginator = s3.get_paginator.return_value
        paginator.paginate.side_effect = lambda **kwargs: [
            {"Contents": objects_by_prefix[kwargs["Prefix"]]}
        ]
        s3.get_object.side_effect = lambda **kwargs: {
            "Body": MagicMock(
                read=lambda: json.dumps(
                    {"mmlu": {"accuracy": scores_by_key[kwargs["Key"]]}}
                ).encode()
            )
        }

        session.boto_session.client.return_value = s3
        assert first.scores()["accuracy"] == 0.1
        assert second.scores()["accuracy"] == 0.9

        assert first.s3_output_path == OUTPUT + "job-a/"
        assert second.s3_output_path == OUTPUT + "job-b/"

    def test_picks_the_newest_scores_object(self):
        execution, _ = _completed_execution()
        old = datetime.datetime(2026, 1, 1)
        new = datetime.datetime(2026, 6, 1)
        pages = [
            {
                "Contents": [
                    {"Key": "eval-output/run-1/eval_results/_scores.json", "LastModified": old},
                    {"Key": "eval-output/run-2/eval_results/_scores.json", "LastModified": new},
                    {"Key": "eval-output/run-2/other.json", "LastModified": new},
                ]
            }
        ]
        s3 = self._s3_mock(pages, json.dumps({"mmlu": {"accuracy": 0.91}}).encode())

        with patch("boto3.client", return_value=s3):
            scores = execution.scores()

        assert s3.get_object.call_args.kwargs["Key"].endswith("run-2/eval_results/_scores.json")
        assert scores["accuracy"] == 0.91
        assert scores["mmlu_accuracy"] == 0.91

    def test_lists_with_a_delimiter_safe_prefix(self):
        """A trailing slash stops a sibling prefix from being listed at all."""
        execution, _ = _completed_execution(s3_output_path="s3://test-bucket/eval-output")
        pages = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/run-1/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 6, 1),
                    }
                ]
            }
        ]
        s3 = self._s3_mock(pages, json.dumps({"mmlu": {"accuracy": 0.4}}).encode())

        with patch("boto3.client", return_value=s3):
            execution.scores()

        assert s3.get_paginator.return_value.paginate.call_args.kwargs["Prefix"] == "eval-output/"

    @pytest.mark.parametrize(
        "unrelated_key",
        [
            # Nested deeper than the job's own run-* directory: another job's run.
            "eval-output/other-job/run-9/eval_results/_scores.json",
            # No run-* segment at all.
            "eval-output/eval_results/_scores.json",
            # A directory that merely starts like run-*, one level too deep.
            "eval-output/runs/run-1/eval_results/_scores.json",
            # Right suffix, wrong depth.
            "eval-output/run-1/nested/eval_results/_scores.json",
        ],
    )
    def test_unrelated_keys_ending_in_the_suffix_do_not_match(self, unrelated_key):
        """Regression: matching a bare suffix returns another job's scores.

        Each key below ends in eval_results/_scores.json and is newer than the
        job's own, so a suffix-only implementation silently returns the wrong
        metrics. Fails on any implementation that is not depth-anchored.
        """
        execution, _ = _completed_execution()
        pages = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/run-1/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 1, 1),
                    },
                    {"Key": unrelated_key, "LastModified": datetime.datetime(2026, 6, 1)},
                ]
            }
        ]
        s3 = self._s3_mock(pages, json.dumps({"mmlu": {"accuracy": 0.7}}).encode())

        with patch("boto3.client", return_value=s3):
            execution.scores()

        assert s3.get_object.call_args.kwargs["Key"] == (
            "eval-output/run-1/eval_results/_scores.json"
        )

    def test_only_unrelated_candidates_is_treated_as_no_scores(self):
        execution, _ = _completed_execution()
        pages = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/other-job/run-9/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 6, 1),
                    }
                ]
            }
        ]
        s3 = self._s3_mock(pages, b"")

        with patch("boto3.client", return_value=s3):
            with pytest.raises(FileNotFoundError, match="_scores.json"):
                execution.scores()

    def test_raises_when_no_scores_object_exists(self):
        execution, _ = _completed_execution()
        s3 = self._s3_mock([{"Contents": []}], b"")

        with patch("boto3.client", return_value=s3):
            with pytest.raises(FileNotFoundError, match="_scores.json"):
                execution.scores()

    def test_raises_without_an_output_path(self):
        execution, _ = _completed_execution(s3_output_path=None)
        with pytest.raises(ValueError, match="s3_output_path"):
            execution.scores()

    @pytest.mark.parametrize("status", [None, "InProgress", "Failed", "Stopped"])
    def test_scores_before_completion_raises(self, status):
        """Regression: reading scores mid-flight returns stale or absent metrics."""
        execution, _ = _make_execution(job_status=status)

        with patch("boto3.client") as mock_boto3_client:
            with pytest.raises(ValueError, match="Cannot read scores"):
                execution.scores()

        mock_boto3_client.assert_not_called()

    def test_show_results_refuses_before_completion(self):
        execution, client = _make_execution(job_status="InProgress")
        client.describe_job.return_value = {"JobStatus": "InProgress"}

        with pytest.raises(ValueError, match="Cannot read scores"):
            execution.show_results()

    def test_show_results_returns_the_scores_once_completed(self, capsys):
        execution, _ = _completed_execution()
        pages = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/run-1/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 6, 1),
                    }
                ]
            }
        ]
        s3 = self._s3_mock(pages, json.dumps({"mmlu": {"accuracy": 0.5}}).encode())

        with patch("boto3.client", return_value=s3):
            scores = execution.show_results()

        assert scores["accuracy"] == 0.5
        assert "accuracy" in capsys.readouterr().out

    def test_show_results_refreshes_a_job_that_has_since_completed(self, capsys):
        execution, client = _make_execution(job_status="InProgress")
        client.describe_job.return_value = {"JobStatus": "Completed"}
        pages = [
            {
                "Contents": [
                    {
                        "Key": "eval-output/run-1/eval_results/_scores.json",
                        "LastModified": datetime.datetime(2026, 6, 1),
                    }
                ]
            }
        ]
        s3 = self._s3_mock(pages, json.dumps({"mmlu": {"accuracy": 0.6}}).encode())

        with patch("boto3.client", return_value=s3):
            assert execution.show_results()["accuracy"] == 0.6


class TestRunSummaryRetrieval:
    """run_summary() reads the newest run-*/eval_results/_run_summary_record.json."""

    RECORD = {
        "eventName": "aws.sagemaker.evaluation.run_result",
        "attributes": {
            "aws.sagemaker.evaluation.verdict": "FAIL",
            "aws.sagemaker.evaluation.samples.total": 10,
            "aws.sagemaker.evaluation.samples.passed": 7,
            "aws.sagemaker.evaluation.aggregation.accuracy_mean": 0.7,
            "aws.sagemaker.evaluation.benchmark_pass_condition.mean_bar": "FAIL",
            "service.name": "sagemaker-evaluation",
        },
    }

    @staticmethod
    def _s3_mock(keys, body):
        s3 = MagicMock()
        s3.get_paginator.return_value.paginate.return_value = [
            {"Contents": [{"Key": k, "LastModified": t} for k, t in keys]}
        ]
        s3.get_object.return_value = {"Body": MagicMock(read=lambda: body)}
        return s3

    def test_returns_the_attributes_without_the_namespace(self):
        execution, _ = _completed_execution()
        old = datetime.datetime(2026, 1, 1)
        new = datetime.datetime(2026, 6, 1)
        s3 = self._s3_mock(
            [
                ("eval-output/run-1/eval_results/_run_summary_record.json", old),
                ("eval-output/run-2/eval_results/_run_summary_record.json", new),
                ("eval-output/run-2/eval_results/_scores.json", new),
            ],
            json.dumps(self.RECORD).encode(),
        )

        with patch("boto3.client", return_value=s3):
            summary = execution.run_summary()

        assert s3.get_object.call_args.kwargs["Key"] == (
            "eval-output/run-2/eval_results/_run_summary_record.json"
        )
        assert summary["verdict"] == "FAIL"
        assert summary["samples.passed"] == 7
        assert summary["aggregation.accuracy_mean"] == 0.7
        assert summary["benchmark_pass_condition.mean_bar"] == "FAIL"
        # Attributes outside the namespace are kept as they are.
        assert summary["service.name"] == "sagemaker-evaluation"

    def test_is_none_for_a_run_without_a_record(self):
        """A v2.0.0 criteria run writes _criteria.json and no run summary record."""
        execution, _ = _completed_execution()
        s3 = self._s3_mock(
            [("eval-output/run-1/eval_results/_criteria.json", datetime.datetime(2026, 6, 1))],
            b"",
        )

        with patch("boto3.client", return_value=s3):
            assert execution.run_summary() is None
        s3.get_object.assert_not_called()

    def test_reading_a_record_warns_that_v0_1_0_is_in_preview(self):
        from sagemaker.train.common_utils.preview import SageMakerPreviewWarning

        execution, _ = _completed_execution()
        s3 = self._s3_mock(
            [
                (
                    "eval-output/run-1/eval_results/_run_summary_record.json",
                    datetime.datetime(2026, 6, 1),
                )
            ],
            json.dumps(self.RECORD).encode(),
        )

        with patch("boto3.client", return_value=s3):
            with pytest.warns(SageMakerPreviewWarning, match="run summary") as caught:
                execution.run_summary()

        # Attributed to the caller's line, not the SDK or its telemetry wrapper.
        assert [w.filename for w in caught] == [__file__]

    def test_no_record_means_no_preview_warning(self):
        import warnings

        execution, _ = _completed_execution()
        s3 = self._s3_mock(
            [("eval-output/run-1/eval_results/_criteria.json", datetime.datetime(2026, 6, 1))],
            b"",
        )

        with patch("boto3.client", return_value=s3), warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert execution.run_summary() is None

    def test_another_jobs_record_is_not_read(self):
        execution, _ = _completed_execution()
        s3 = self._s3_mock(
            [
                (
                    "eval-output/other-job/run-9/eval_results/_run_summary_record.json",
                    datetime.datetime(2026, 6, 1),
                )
            ],
            b"",
        )

        with patch("boto3.client", return_value=s3):
            assert execution.run_summary() is None

    def test_refuses_before_the_job_completes(self):
        execution, _ = _make_execution(job_status="InProgress")
        with pytest.raises(ValueError, match="wait\\(\\)"):
            execution.run_summary()


class TestFlattenScores:
    """CEL expressions reference bare metric names; task prefixes disambiguate."""

    def test_flattens_bare_and_task_prefixed_names(self):
        assert _flatten_scores({"mmlu": {"accuracy": 0.9}}) == {
            "accuracy": 0.9,
            "mmlu_accuracy": 0.9,
        }

    def test_first_task_wins_the_bare_name(self):
        flat = _flatten_scores({"a": {"score": 1}, "b": {"score": 2}})
        assert flat["score"] == 1
        assert flat["a_score"] == 1
        assert flat["b_score"] == 2

    def test_scalar_metrics_pass_through(self):
        assert _flatten_scores({"total": 42}) == {"total": 42}


class TestPipelineCapture:
    """Under a PipelineSession, evaluate() must capture rather than submit.

    The producer half of composing a `JobStep`: declare a caller name the resolver
    recognises, hand the assembled CreateJob request to the session, and make the
    job's output prefix resolve per execution instead of per build.
    """

    @staticmethod
    def _pipeline_session():
        """A real PipelineSession with only its outbound edges stubbed.

        `_intercept_create_request` is deliberately NOT mocked: these tests assert on
        the `_JobStepArguments` it really builds.
        """
        session = PipelineSession()
        session.sagemaker_client = MagicMock()
        session.sagemaker_config = {}
        return session

    @staticmethod
    def _resolve(value):
        """Resolve an encoded document to text, the way the service would."""
        if isinstance(value, str):
            return value
        if isinstance(value, Join):
            return value.on.join(TestPipelineCapture._resolve(item) for item in value.values)
        if isinstance(value, ExecutionVariable):
            return "EXEC-ID"
        raise AssertionError("unexpected value in encoded document: %r" % (value,))

    # --- the declared caller name ---------------------------------------------

    def test_declares_the_create_job_caller_name(self):
        """`JobStep`'s guard accepts only this value."""
        assert GenAIEvaluator._pipeline_caller_name == "create_job"

    def test_caller_name_is_a_plain_string_on_the_class(self):
        """ClassVar, not a pydantic private attr.

        Declared without `ClassVar` pydantic wraps it in a `ModelPrivateAttr`, which
        reads correctly off an instance but not off the class.
        """
        assert isinstance(GenAIEvaluator.__dict__["_pipeline_caller_name"], str)
        assert "_pipeline_caller_name" not in GenAIEvaluator.model_fields

    def test_resolver_returns_the_declared_name(self):
        """The seam this quest opens: a resolver path that can yield "create_job".

        Nothing else in the resolver produces it -- the four duck-typed branches
        return train/transform/run/tune -- so without this declaration `JobStep`'s
        guard is unreachable from any producer.
        """
        assert retrieve_caller_name(_make_evaluator()) == "create_job"

    def test_resolver_does_not_mistake_the_evaluator_for_a_trainer(self):
        """Order matters in the resolver; a misroute would compose a TrainingStep."""
        evaluator = _make_evaluator()
        assert retrieve_caller_name(evaluator) != "train"
        assert not hasattr(evaluator, "training_image")

    # --- capture instead of submission ----------------------------------------

    def test_evaluate_returns_step_arguments_and_submits_nothing(self):
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)
        client = MagicMock()

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.warns(UserWarning, match="No Wait"):
                step_args = evaluator.evaluate()

        assert isinstance(step_args, _StepArguments)
        assert step_args.caller_name == "create_job"
        client.create_job.assert_not_called()

    def test_telemetry_decorator_does_not_swallow_the_step_arguments(self):
        """`_telemetry_emitter` is the outer decorator, so it must return through.

        If it returned None the step would receive nothing and `JobStep` would raise
        "step_args input is required" with no hint as to why.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                assert evaluator.evaluate() is not None

    def test_executing_the_captured_call_populates_the_session_context(self):
        """This is what `JobStep.arguments` does, and still nothing is submitted."""
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)
        client = MagicMock()

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.warns(UserWarning):
                step_args = evaluator.evaluate()
            execute_job_functions(step_args)

        context = session.context
        assert isinstance(context, _JobStepArguments)
        assert context.caller_name == "create_job"
        client.create_job.assert_not_called()

    def test_captured_request_carries_the_create_job_envelope(self):
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        args = session.context.args
        assert args["RoleArn"] == ROLE
        assert args["JobCategory"] == GENAI_EVALUATION_JOB_CATEGORY
        assert args["JobConfigSchemaVersion"] == GENAI_EVALUATION_SCHEMA_VERSION

    def test_job_name_is_left_in_the_captured_request(self):
        """Popping it here would make trim_request_dict's opt-in branch unreachable.

        `trim_request_dict`'s `use_custom_job_prefix` branch is `if job_key in
        request_dict:`, so a producer that pops the key silently gives a user who
        opted into custom job prefixes nothing. The step owns that decision.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        assert session.context.args["JobName"].startswith(JOB_NAME_BASE + "-")

    def test_capture_prints_no_banner(self, capsys):
        """The submission banner announces a job that was not submitted."""
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        assert "GenAI Evaluation Job" not in capsys.readouterr().out

    # --- the output path expression -------------------------------------------

    def test_captured_document_is_the_raw_config_dict(self):
        """JobStep scopes the output path and encodes; the producer hands the dict."""
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        document = session.context.args["JobConfigDocument"]
        assert isinstance(document, dict)
        assert document["OutputDataConfig"]["S3OutputPath"] == OUTPUT

    def test_captured_output_path_omits_the_build_time_job_name(self):
        """The minted name is dropped by trim_request_dict, so baking it in is wrong.

        The job name the producer mints at build time is not the name the job runs
        under, so a name-scoped path would make every execution share one prefix,
        and `_fetch_scores` takes the newest match under the prefix.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        minted = session.context.args["JobName"]
        document = session.context.args["JobConfigDocument"]
        assert minted not in document["OutputDataConfig"]["S3OutputPath"]

    def test_captured_tags_already_pascal_case_are_unchanged(self):
        session = self._pipeline_session()
        evaluator = _make_evaluator(
            sagemaker_session=session, tags=[{"Key": "Project", "Value": "beta"}]
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        assert session.context.args["Tags"] == [{"Key": "Project", "Value": "beta"}]

    def test_tags_survive_capture_so_project_tagging_composes(self):
        session = self._pipeline_session()
        evaluator = _make_evaluator(
            sagemaker_session=session, tags=[{"Key": "sagemaker:project-id", "Value": "p-1"}]
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        assert session.context.args["Tags"] == [
            {"Key": "sagemaker:project-id", "Value": "p-1"}
        ]

    def test_tags_are_omitted_from_the_captured_request_when_unset(self):
        session = self._pipeline_session()
        evaluator = _make_evaluator(sagemaker_session=session)

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        assert "Tags" not in session.context.args


class TestPipelineVariableIdentity:
    """A candidate identity may be named by an upstream step, not just a literal.

    What makes a fine-tune and its evaluation one pipeline: the fine-tune's
    output model package does not exist at authoring time, so the identity has
    to carry a property reference the pipeline service resolves at execution.
    """

    @staticmethod
    def _pipeline_session():
        session = PipelineSession()
        session.sagemaker_client = MagicMock()
        session.sagemaker_config = {}
        return session

    @staticmethod
    def _finetune_output():
        """A serverless fine-tune step's output model package reference.

        ``DescribeTrainingJobResponse`` carries ``OutputModelPackageArn``, so this
        is the shape of ``finetune_step.properties.OutputModelPackageArn``.
        """
        return Properties(
            step_name="finetune", shape_name="DescribeTrainingJobResponse"
        ).OutputModelPackageArn

    # --- the fields accept a pipeline variable --------------------------------

    def test_input_model_package_arn_accepts_a_step_property(self):
        """Declared ``Optional[str]`` this is a pydantic string_type error."""
        reference = self._finetune_output()
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=reference,
        )
        assert evaluator.input_model_package_arn is reference

    def test_endpoint_arn_accepts_a_pipeline_variable(self):
        endpoint = ParameterString("EndpointArn")
        evaluator = _make_evaluator(
            model=None, inference_provider="SAGEMAKER", endpoint_arn=endpoint
        )
        assert evaluator.endpoint_arn is endpoint

    def test_a_pipeline_variable_identity_satisfies_the_identity_rule(self):
        """The root validator must count a reference as naming the candidate.

        It tests the ARN fields for presence, so a reference has to be truthy
        there or a SAGEMAKER candidate would be reported as unnamed.
        """
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=self._finetune_output(),
        )
        identity = evaluator.build_config()["EvaluationCandidate"]["Models"][0][
            "ModelIdentity"
        ]
        assert identity["ModelId"] == SM_BASE_MODEL
        assert identity["InputModelPackageArn"] is evaluator.input_model_package_arn

    # --- widening the type must not drop the literal checks -------------------

    def test_a_literal_non_arn_is_still_rejected(self):
        with pytest.raises(ValueError, match="must be an ARN"):
            _make_evaluator(
                model=SM_BASE_MODEL,
                inference_provider="SAGEMAKER",
                input_model_package_arn="my-model-package",
            )

    def test_a_literal_non_arn_endpoint_is_still_rejected(self):
        with pytest.raises(ValueError, match="must be an ARN"):
            _make_evaluator(
                model=None, inference_provider="SAGEMAKER", endpoint_arn="my-endpoint"
            )

    def test_a_reference_is_still_rejected_for_a_bedrock_candidate(self):
        """BEDROCK names its candidate by ``model`` alone, reference or not."""
        with pytest.raises(ValueError, match="only to inference_provider='SAGEMAKER'"):
            _make_evaluator(input_model_package_arn=self._finetune_output())

    # --- the reference survives to the pipeline definition --------------------

    def test_captured_document_carries_the_reference_unresolved(self):
        """The producer hands the raw dict; nothing may stringify the reference."""
        session = self._pipeline_session()
        reference = self._finetune_output()
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=reference,
            sagemaker_session=session,
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                execute_job_functions(evaluator.evaluate())

        document = session.context.args["JobConfigDocument"]
        identity = document["EvaluationCandidate"]["Models"][0]["ModelIdentity"]
        assert identity["InputModelPackageArn"] is reference

    def test_the_step_encodes_the_reference_as_a_get_expression(self):
        """What `JobStep` hands the definition serialiser.

        ``JobConfigDocument`` is one JSON string member, so a reference inside it
        cannot be rewritten in place: the document becomes a ``Join`` over literal
        JSON text and the reference, which resolves to the document at execution.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=self._finetune_output(),
            sagemaker_session=session,
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                step = JobStep(name="evaluate", step_args=evaluator.evaluate())
            document = step.arguments["JobConfigDocument"]

        assert isinstance(document, Join)
        assert {"Get": "Steps.finetune.OutputModelPackageArn"} in [
            value.expr for value in document.values if not isinstance(value, str)
        ]

    def test_the_encoded_reference_lands_in_a_json_string_position(self):
        """A reference spliced outside quotes would produce a malformed document.

        The encoder emits finished JSON text, so the fragments either side of the
        reference have to be the quotes that make it a string value.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=self._finetune_output(),
            sagemaker_session=session,
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                step = JobStep(name="evaluate", step_args=evaluator.evaluate())
            document = step.arguments["JobConfigDocument"]

        values = document.values
        index = next(
            i
            for i, value in enumerate(values)
            if not isinstance(value, str)
            and getattr(value, "expr", None)
            == {"Get": "Steps.finetune.OutputModelPackageArn"}
        )
        assert values[index - 1].endswith('"InputModelPackageArn": "')
        assert values[index + 1].startswith('"')

    def test_the_referenced_step_becomes_an_upstream_dependency(self):
        """The compiler must see the reference through the encoded document.

        Nothing else ties the evaluation to the fine-tune, so if the reference
        were invisible here the two steps would be unordered.
        """
        session = self._pipeline_session()
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=self._finetune_output(),
            sagemaker_session=session,
        )

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                step = JobStep(name="evaluate", step_args=evaluator.evaluate())
            upstream = StepsCompiler.get_upstream_steps_from_step_arguments(
                step.arguments
            )

        assert "finetune" in upstream

    # --- the direct path cannot submit a reference ----------------------------

    def test_direct_submission_refuses_a_pipeline_variable(self):
        """Without this the banner's %s formatting raises from PipelineVariable.

        A reference has no value outside a pipeline execution, so submitting it
        is never what the caller meant; the message has to say which field and
        what to do instead.
        """
        evaluator = _make_evaluator(
            model=SM_BASE_MODEL,
            inference_provider="SAGEMAKER",
            input_model_package_arn=self._finetune_output(),
        )
        client = MagicMock()

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.raises(ValueError, match="input_model_package_arn.*pipeline variable"):
                evaluator.evaluate()

        client.create_job.assert_not_called()


    # --- the output prefix may be a pipeline variable -------------------------

    def test_s3_output_path_accepts_a_pipeline_variable(self):
        prefix = ParameterString("OutputPrefix")
        evaluator = _make_evaluator(s3_output_path=prefix)
        assert evaluator.s3_output_path is prefix
        assert evaluator.build_config()["OutputDataConfig"]["S3OutputPath"] is prefix

    def test_a_literal_non_s3_output_path_is_still_rejected(self):
        with pytest.raises(ValueError, match="must be an s3:// URI"):
            _make_evaluator(s3_output_path="my-bucket/eval-output/")

    def test_direct_submission_refuses_a_variable_output_path(self):
        """The direct path appends the job name with ``rstrip``, which a variable lacks."""
        evaluator = _make_evaluator(s3_output_path=ParameterString("OutputPrefix"))
        client = MagicMock()

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.raises(ValueError, match="s3_output_path.*pipeline variable"):
                evaluator.evaluate()

        client.create_job.assert_not_called()

class TestDirectSubmissionIsUnchanged:
    """Adding the pipeline path must not move the non-pipeline path at all."""

    def test_document_is_byte_identical_to_a_plain_json_dumps(self):
        """The encoder must be transparent when no pipeline variable is present."""
        evaluator = _make_evaluator(sample_record_count=5)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        expected_config = evaluator.build_config()
        expected_config["OutputDataConfig"]["S3OutputPath"] = execution.s3_output_path
        assert client.create_job.call_args.kwargs["JobConfigDocument"] == json.dumps(
            expected_config
        )

    def test_minted_job_name_is_still_interpolated_into_the_output_path(self):
        evaluator = _make_evaluator()
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        assert execution.s3_output_path == OUTPUT + execution.job_name + "/"

    def test_tags_are_forwarded_without_normalisation(self):
        """Normalising here would change what a non-pipeline caller sends today."""
        tags = [{"key": "lower", "value": "case"}]
        evaluator = _make_evaluator(tags=tags)
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            evaluator.evaluate()

        assert client.create_job.call_args.kwargs["Tags"] == tags

    def test_an_execution_handle_is_still_returned(self):
        evaluator = _make_evaluator()
        client = MagicMock()
        client.create_job.return_value = {"JobArn": JOB_ARN}

        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            execution = evaluator.evaluate()

        assert isinstance(execution, GenAIEvaluationExecution)
        assert execution.job_arn == JOB_ARN


class TestPipelineVariableDatasetAndTags:
    """`dataset` and tag values may be pipeline variables (JsonGet/Join)."""

    @staticmethod
    def _jsonget(path):
        from sagemaker.core.workflow.functions import JsonGet
        from sagemaker.core.workflow.properties import PropertyFile

        property_file = PropertyFile(
            name="prep", output_name="prep", path="prep.json"
        )
        return JsonGet(step_name="prep", property_file=property_file, json_path=path)

    @staticmethod
    def _session():
        session = PipelineSession()
        session.sagemaker_client = MagicMock()
        session.sagemaker_config = {}
        return session

    def test_dataset_accepts_a_pipeline_variable(self):
        value = self._jsonget("dataset_s3")
        evaluator = _make_evaluator(dataset=value)
        assert evaluator.dataset is value
        assert evaluator.build_config()["EvaluationDataset"]["DataSource"]["S3DataSource"][
            "S3Uri"
        ] is value

    def test_literal_dataset_still_validated(self):
        with pytest.raises(ValueError, match="must be an s3:// URI"):
            _make_evaluator(dataset="not-s3")

    def test_tag_values_accept_pipeline_variables(self):
        value = self._jsonget("arn")
        evaluator = _make_evaluator(tags=[{"Key": "k", "Value": value}])
        assert evaluator.tags[0]["Value"] is value

    def test_pipeline_values_serialize_under_a_pipeline_session(self):
        dataset = self._jsonget("dataset_s3")
        tag_value = Join(on="/", values=["x", self._jsonget("arn")])
        evaluator = _make_evaluator(
            dataset=dataset,
            tags=[{"Key": "k", "Value": tag_value}, {"Key": "lit", "Value": "v"}],
            sagemaker_session=self._session(),
        )
        with patch.object(GenAIEvaluator, "_resolve_client", return_value=MagicMock()):
            with pytest.warns(UserWarning):
                step = JobStep(name="evaluate", step_args=evaluator.evaluate())
            arguments = step.arguments

        tags = arguments["Tags"]
        assert tags[1] == {"Key": "lit", "Value": "v"}
        assert tags[0]["Value"].expr == tag_value.expr
        document = arguments["JobConfigDocument"]
        assert any(
            getattr(v, "expr", None) == dataset.expr
            for v in document.values
            if not isinstance(v, str)
        )

    def test_direct_path_rejects_pipeline_dataset(self):
        evaluator = _make_evaluator(dataset=self._jsonget("dataset_s3"))
        client = MagicMock()
        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.raises(ValueError, match="dataset.*pipeline variable"):
                evaluator.evaluate()
        client.create_job.assert_not_called()

    def test_direct_path_rejects_pipeline_tag_value(self):
        evaluator = _make_evaluator(tags=[{"Key": "k", "Value": self._jsonget("arn")}])
        client = MagicMock()
        with patch.object(GenAIEvaluator, "_resolve_client", return_value=client):
            with pytest.raises(ValueError, match="tags.*pipeline variable"):
                evaluator.evaluate()
        client.create_job.assert_not_called()

    def test_direct_path_rejects_non_str_tag_value(self):
        with pytest.raises(ValueError):
            _make_evaluator(tags=[{"Key": "k", "Value": 5}])
