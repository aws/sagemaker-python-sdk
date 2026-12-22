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

import pytest
from unittest.mock import patch, MagicMock
import json

from sagemaker.ai_registry.evaluator import Evaluator, EvaluatorMethod
from sagemaker.ai_registry.air_constants import (
    RESPONSE_KEY_HUB_CONTENT_VERSION,
    RESPONSE_KEY_HUB_CONTENT_ARN,
    RESPONSE_KEY_CREATION_TIME,
    RESPONSE_KEY_LAST_MODIFIED_TIME,
    REWARD_FUNCTION,
    REWARD_PROMPT,
)

DUMMY_ROLE = "arn:aws:iam::123456789012:role/SageMakerRole"


def _keywords_from_import_call(mock_air_hub):
    """Extract the SearchKeyword strings passed to import_hub_content."""
    tags = mock_air_hub.import_hub_content.call_args.kwargs["tags"]
    return [f"{tag[0]}:{tag[1]}" for tag in tags]


def _imported_json_content(mock_air_hub):
    """The JsonContent passed to import_hub_content, parsed."""
    document = json.loads(mock_air_hub.import_hub_content.call_args.kwargs["hub_content_document"])
    assert document["SubType"] == "AWS/Evaluator"
    return json.loads(document["JsonContent"])


def _describe_response(json_content, version="1.0.0"):
    return {
        "HubContentName": "test-eval",
        "HubContentArn": "test-arn",
        "HubContentVersion": version,
        "HubContentStatus": "Available",
        "HubContentDocument": json.dumps(
            {"SubType": "AWS/Evaluator", "JsonContent": json.dumps(json_content)}
        ),
        "HubContentSearchKeywords": ["method:lambda"],
        "CreationTime": "2024-01-01",
        "LastModifiedTime": "2024-01-01",
    }


JUDGE_MODELS = [{"InferenceProvider": "Bedrock", "ModelId": "anthropic.claude-haiku-4-5"}]
OUTPUT_METRICS = [{"Name": "accuracy", "Type": "number", "Direction": "higher_is_better"}]
V2_1_JUDGE = {
    "SchemaVersion": "2.1.0",
    "Reference": "s3://bucket/judges/accuracy.txt",
    "EvaluatorType": REWARD_PROMPT,
    "JudgeModels": JUDGE_MODELS,
    "OutputMetrics": OUTPUT_METRICS,
    "TimeoutSeconds": 60,
}


class TestEvaluator:
    def test_init_stores_sagemaker_session(self):
        session = MagicMock()

        evaluator = Evaluator(name="test", version="1.0.0", arn="arn", sagemaker_session=session)

        assert evaluator.sagemaker_session is session
        assert evaluator.description is None

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_refresh_uses_constructor_session(self, mock_air_hub):
        session = MagicMock()
        mock_air_hub.describe_hub_content.return_value = {
            "HubContentName": "test",
            "HubContentArn": "arn",
            "HubContentVersion": "1.0.0",
            "HubContentStatus": "Available",
            "HubContentDocument": json.dumps(
                {
                    "SubType": "AWS/Evaluator",
                    "JsonContent": json.dumps(
                        {"Reference": "ref", "EvaluatorType": REWARD_FUNCTION}
                    ),
                }
            ),
            "HubContentSearchKeywords": ["method:lambda"],
        }

        Evaluator(name="test", version="1.0.0", arn="arn", sagemaker_session=session).refresh()

        assert mock_air_hub.describe_hub_content.call_args.kwargs["session"] is session

    @pytest.fixture(autouse=True)
    def stub_aws_resolution(self):
        """Keep these unit tests offline.

        ``Evaluator.create`` builds a default ``Session``, auto-detects the Studio domain
        ID (STS ``GetCallerIdentity``) and resolves/validates an execution role (IAM
        ``SimulatePrincipalPolicy``); constructing the entity also derives the hub name
        from the caller's account. Unmocked, those reach real AWS and make the suite slow
        and flaky — CI hit ``Throttling: Rate exceeded`` on ``SimulatePrincipalPolicy``.

        ``AIRHub`` is patched on the base-entity module as well as on ``evaluator``, since
        ``AIRHubEntity.__init__`` resolves the hub name through its own import.
        """
        session = MagicMock()
        with (
            patch("sagemaker.ai_registry.evaluator.Session", return_value=session),
            patch("sagemaker.ai_registry.evaluator._get_current_domain_id", return_value=None),
            patch(
                "sagemaker.train.defaults.TrainDefaults.get_sagemaker_session",
                return_value=session,
            ),
            patch("sagemaker.train.defaults.TrainDefaults.get_role", return_value=DUMMY_ROLE),
            patch(
                "sagemaker.ai_registry.air_hub_entity.AIRHub.get_hub_name",
                return_value="test-hub",
            ),
        ):
            yield

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_with_lambda_arn(self, mock_air_hub):
        mock_air_hub.import_hub_content.return_value = {"HubContentArn": "test-arn"}
        mock_air_hub.describe_hub_content.return_value = {
            RESPONSE_KEY_HUB_CONTENT_VERSION: "1.0.0",
            RESPONSE_KEY_HUB_CONTENT_ARN: "test-arn",
            RESPONSE_KEY_CREATION_TIME: "2024-01-01",
            RESPONSE_KEY_LAST_MODIFIED_TIME: "2024-01-01",
        }

        evaluator = Evaluator.create(
            name="test-evaluator",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
        )

        assert evaluator.name == "test-evaluator"
        assert evaluator.version == "1.0.0"
        assert evaluator.method == EvaluatorMethod.LAMBDA
        mock_air_hub.import_hub_content.assert_called_once()

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_with_byoc(self, mock_air_hub, mock_boto3, mock_default_bucket):
        mock_lambda_client = MagicMock()
        mock_boto3.client.return_value = mock_lambda_client
        mock_lambda_client.create_function.return_value = {"FunctionArn": "lambda-arn"}

        mock_air_hub.upload_to_s3.return_value = "s3://bucket/path"
        mock_air_hub.import_hub_content.return_value = {"HubContentArn": "test-arn"}
        mock_air_hub.describe_hub_content.return_value = {
            RESPONSE_KEY_HUB_CONTENT_VERSION: "1.0.0",
            RESPONSE_KEY_HUB_CONTENT_ARN: "test-arn",
            RESPONSE_KEY_CREATION_TIME: "2024-01-01",
            RESPONSE_KEY_LAST_MODIFIED_TIME: "2024-01-01",
        }

        with (
            patch("zipfile.ZipFile") as mock_zip,
            patch("os.path.splitext", return_value=("function", ".py")),
            patch("os.path.basename", return_value="function.py"),
        ):

            mock_zip_instance = MagicMock()
            mock_zip.return_value.__enter__.return_value = mock_zip_instance

            evaluator = Evaluator.create(
                name="test-evaluator",
                source="/local/path/function.py",
                type=REWARD_FUNCTION,
                wait=False,
            )

        assert evaluator.method == EvaluatorMethod.BYOC
        mock_air_hub.upload_to_s3.assert_called_once()
        mock_lambda_client.create_function.assert_called_once()
        call_kwargs = mock_lambda_client.create_function.call_args[1]
        assert call_kwargs["Handler"] == "lambda_function.lambda_handler"
        assert call_kwargs["Timeout"] == 120

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_reward_function_always_sets_identity_keywords(self, mock_air_hub):
        """RewardFunction evaluators must always carry the full identity keyword set."""
        mock_air_hub.import_hub_content.return_value = {"HubContentArn": "test-arn"}
        mock_air_hub.describe_hub_content.return_value = {
            RESPONSE_KEY_HUB_CONTENT_VERSION: "1.0.0",
            RESPONSE_KEY_HUB_CONTENT_ARN: "test-arn",
            RESPONSE_KEY_CREATION_TIME: "2024-01-01",
            RESPONSE_KEY_LAST_MODIFIED_TIME: "2024-01-01",
        }

        Evaluator.create(
            name="test-evaluator",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
        )

        keywords = _keywords_from_import_call(mock_air_hub)
        assert "@subtype:aws/evaluator" in keywords
        assert "@evaluatortype:rewardfunction" in keywords
        assert "@contenttype:byolambda" in keywords
        assert "method:lambda" in keywords

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_reward_prompt_always_sets_identity_keywords(self, mock_air_hub):
        """RewardPrompt evaluators have no method but must still be Studio-visible.

        Regression test for P467494019: identity keywords (@subtype/@evaluatortype/
        @contenttype) were previously gated on ``method is not None``, so reward prompts
        registered with no keywords and were invisible in Studio.
        """
        mock_air_hub.upload_to_s3.return_value = "s3://bucket/path/prompt.txt"
        mock_air_hub.import_hub_content.return_value = {"HubContentArn": "test-arn"}
        mock_air_hub.describe_hub_content.return_value = {
            RESPONSE_KEY_HUB_CONTENT_VERSION: "1.0.0",
            RESPONSE_KEY_HUB_CONTENT_ARN: "test-arn",
            RESPONSE_KEY_CREATION_TIME: "2024-01-01",
            RESPONSE_KEY_LAST_MODIFIED_TIME: "2024-01-01",
        }

        Evaluator.create(
            name="test-prompt-evaluator",
            source="s3://bucket/path/prompt.txt",
            type=REWARD_PROMPT,
            wait=False,
        )

        keywords = _keywords_from_import_call(mock_air_hub)
        assert "@subtype:aws/evaluator" in keywords
        assert "@evaluatortype:rewardprompt" in keywords
        assert "@contenttype:byocode" in keywords

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_get_all(self, mock_air_hub):
        mock_air_hub.list_hub_content.return_value = {
            "items": [
                {
                    "HubContentName": "eval1",
                    "HubContentVersion": "1.0.0",
                    "HubContentArn": "arn1",
                    "HubContentStatus": "Available",
                    "HubContentDocument": json.dumps(
                        {
                            "JsonContent": json.dumps(
                                {"Reference": "ref1", "SubType": "AWS/Evaluator"}
                            )
                        }
                    ),
                    "HubContentSearchKeywords": ["method:lambda"],
                    "CreationTime": "2024-01-01",
                    "LastModifiedTime": "2024-01-01",
                }
            ],
            "next_token": None,
        }

        evaluator_list = Evaluator.get_all()

        assert evaluator_list.next_token is None

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_get_versions(self, mock_air_hub):
        mock_air_hub.list_hub_content_versions.return_value = [
            {"HubContentVersion": "1.0.0"},
            {"HubContentVersion": "2.0.0"},
        ]
        mock_air_hub.describe_hub_content.return_value = {
            "HubContentName": "test-eval",
            "HubContentArn": "test-arn",
            "HubContentVersion": "1.0.0",
            "HubContentStatus": "Available",
            "HubContentDocument": json.dumps(
                {"SubType": "AWS/Evaluator", "JsonContent": json.dumps({"Reference": "ref"})}
            ),
            "HubContentSearchKeywords": ["method:lambda"],
            "CreationTime": "2024-01-01",
            "LastModifiedTime": "2024-01-01",
        }

        evaluator = Evaluator(
            "test", "1.0.0", "arn", "AWS/Evaluator", method=EvaluatorMethod.LAMBDA
        )
        versions = evaluator.get_versions()

        assert len(versions) == 2

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    def test_create_version_success(self, mock_create, mock_air_hub):
        mock_create.return_value = MagicMock()
        mock_air_hub.describe_hub_content.return_value = _describe_response(
            {"Reference": "lambda-arn", "EvaluatorType": REWARD_FUNCTION}
        )

        evaluator = Evaluator(
            "test",
            "1.0.0",
            "arn",
            "AWS/Evaluator",
            method=EvaluatorMethod.LAMBDA,
            reference="lambda-arn",
        )
        result = evaluator.create_version("arn:aws:lambda:us-west-2:123456789012:function:new")

        assert result is True
        mock_create.assert_called_once()
        # The type comes from the stored document, not the entity's (envelope) value.
        assert mock_create.call_args.kwargs["type"] == REWARD_FUNCTION

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_version_failure(self, mock_air_hub):
        mock_air_hub.describe_hub_content.side_effect = Exception("Error")

        evaluator = Evaluator(
            "test", "1.0.0", "arn", "RewardFunction", method=EvaluatorMethod.LAMBDA
        )

        with pytest.raises(RuntimeError, match="Failed to create new version: Error"):
            evaluator.create_version("arn:aws:lambda:us-west-2:123456789012:function:new")

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_without_v2_1_fields_writes_a_v2_0_0_document(self, mock_air_hub):
        """Existing callers, including training, keep getting the v2.0.0 document."""
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        evaluator = Evaluator.create(
            name="test-evaluator",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
        )

        assert _imported_json_content(mock_air_hub) == {
            "Reference": "arn:aws:lambda:us-west-2:123456789012:function:test",
            "EvaluatorType": REWARD_FUNCTION,
        }
        assert mock_air_hub.import_hub_content.call_args.kwargs["document_schema_version"] == (
            "2.0.0"
        )
        assert evaluator.schema_version is None
        assert evaluator.output_metrics is None

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_with_v2_1_fields_writes_a_v2_1_0_document(self, mock_air_hub):
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        evaluator = Evaluator.create(
            name="accuracy-judge",
            source="s3://bucket/judges/accuracy.txt",
            type=REWARD_PROMPT,
            wait=False,
            judge_models=JUDGE_MODELS,
            output_metrics=OUTPUT_METRICS,
            timeout_seconds=60,
        )

        assert _imported_json_content(mock_air_hub) == V2_1_JUDGE
        # Hub picks v2.1.0 from the JsonContent's SchemaVersion; the envelope keeps 2.0.0.
        assert mock_air_hub.import_hub_content.call_args.kwargs["document_schema_version"] == (
            "2.0.0"
        )
        assert evaluator.schema_version == "2.1.0"
        assert evaluator.output_metrics == OUTPUT_METRICS
        assert evaluator.judge_models == JUDGE_MODELS
        assert evaluator.timeout_seconds == 60

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_reward_function_v2_1_fields(self, mock_air_hub):
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        Evaluator.create(
            name="exact-match",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
            output_metrics=OUTPUT_METRICS,
            batch_size=10,
            requires_ground_truth=False,
        )

        content = _imported_json_content(mock_air_hub)
        assert content["SchemaVersion"] == "2.1.0"
        assert content["BatchSize"] == 10
        # False is a value to send, not an unset field.
        assert content["RequiresGroundTruth"] is False
        assert "JudgeModels" not in content
        assert "TimeoutSeconds" not in content

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_get_reads_the_v2_1_fields(self, mock_air_hub):
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)

        evaluator = Evaluator.get("accuracy-judge")

        assert evaluator.type == REWARD_PROMPT
        assert evaluator.schema_version == "2.1.0"
        assert evaluator.output_metrics == OUTPUT_METRICS
        assert evaluator.judge_models == JUDGE_MODELS
        assert evaluator.timeout_seconds == 60
        assert evaluator.batch_size is None

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_refresh_reads_the_v2_1_fields(self, mock_air_hub):
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)

        evaluator = Evaluator(name="accuracy-judge").refresh()

        assert evaluator.schema_version == "2.1.0"
        assert evaluator.output_metrics == OUTPUT_METRICS

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_get_versions_reads_the_type_and_v2_1_fields_from_the_json_content(self, mock_air_hub):
        mock_air_hub.list_hub_content_versions.return_value = [{"HubContentVersion": "1.0.0"}]
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)

        (version,) = Evaluator("accuracy-judge", "1.0.0", "arn").get_versions()

        assert version.type == REWARD_PROMPT
        assert version.output_metrics == OUTPUT_METRICS

    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_version_keeps_the_v2_1_fields(self, mock_air_hub, mock_create):
        """A new version of a v2.1.0 evaluator must not silently drop to v2.0.0.

        Evaluation criteria v0.1.0 reference the evaluator's OutputMetrics by name, and
        Hub rejects a criteria whose scorer declares none.
        """
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE, "2.0.0")

        evaluator = Evaluator("accuracy-judge", "2.0.0", "arn", REWARD_PROMPT)
        evaluator.create_version("s3://bucket/judges/accuracy-v2.txt")

        # This version is described, not the latest.
        assert mock_air_hub.describe_hub_content.call_args.args[2] == "2.0.0"
        kwargs = mock_create.call_args.kwargs
        assert kwargs["type"] == REWARD_PROMPT
        assert kwargs["source"] == "s3://bucket/judges/accuracy-v2.txt"
        assert kwargs["judge_models"] == JUDGE_MODELS
        assert kwargs["output_metrics"] == OUTPUT_METRICS
        assert kwargs["timeout_seconds"] == 60
        assert kwargs["batch_size"] is None

    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_version_replaces_a_field_passed_to_it(self, mock_air_hub, mock_create):
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)
        new_metrics = [{"Name": "accuracy", "Type": "number"}, {"Name": "tone", "Type": "number"}]

        Evaluator("accuracy-judge", "1.0.0", "arn", REWARD_PROMPT).create_version(
            "s3://bucket/judges/accuracy.txt", output_metrics=new_metrics
        )

        kwargs = mock_create.call_args.kwargs
        assert kwargs["output_metrics"] == new_metrics
        assert kwargs["judge_models"] == JUDGE_MODELS

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_byoc_lambda_timeout_matches_timeout_seconds(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        """Lambda must not stop an invocation the evaluator's TimeoutSeconds allows."""
        mock_lambda_client = MagicMock()
        mock_boto3.client.return_value = mock_lambda_client
        mock_lambda_client.create_function.return_value = {"FunctionArn": "lambda-arn"}
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        with patch("zipfile.ZipFile"):
            Evaluator.create(
                name="slow-scorer",
                source="/local/path/function.py",
                type=REWARD_FUNCTION,
                wait=False,
                output_metrics=OUTPUT_METRICS,
                timeout_seconds=300,
            )

        assert mock_lambda_client.create_function.call_args.kwargs["Timeout"] == 300
        assert _imported_json_content(mock_air_hub)["TimeoutSeconds"] == 300

    @pytest.mark.parametrize(
        "evaluator_type, fields, message",
        [
            (REWARD_FUNCTION, {"judge_models": JUDGE_MODELS}, "judge_models applies only"),
            (REWARD_PROMPT, {"batch_size": 5}, "batch_size applies only"),
            (REWARD_PROMPT, {"timeout_seconds": 60}, "Missing: judge_models, output_metrics"),
            (REWARD_PROMPT, {"judge_models": JUDGE_MODELS}, "Missing: output_metrics"),
        ],
    )
    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_field_the_type_cannot_take_is_rejected_before_anything_is_created(
        self, mock_air_hub, mock_boto3, mock_default_bucket, evaluator_type, fields, message
    ):
        """A document Hub would reject must not leave a Lambda or an upload behind."""
        with pytest.raises(ValueError, match=message):
            Evaluator.create(
                name="bad-evaluator",
                source="/local/path/function.py",
                type=evaluator_type,
                wait=False,
                **fields,
            )

        mock_boto3.client.return_value.create_function.assert_not_called()
        mock_air_hub.upload_to_s3.assert_not_called()
        mock_air_hub.import_hub_content.assert_not_called()

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_import_deletes_the_lambda_this_call_created(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        """Any Hub rejection (a range, the preview allowlist) removes the new function."""
        lambda_client = mock_boto3.client.return_value
        lambda_client.create_function.return_value = {"FunctionArn": "new-lambda-arn"}
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with patch("zipfile.ZipFile"):
            with pytest.raises(RuntimeError, match="ValidationException"):
                Evaluator.create(
                    name="slow-scorer",
                    source="/local/path/function.py",
                    type=REWARD_FUNCTION,
                    wait=False,
                    timeout_seconds=500,
                )

        lambda_client.delete_function.assert_called_once_with(FunctionName="new-lambda-arn")

    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_import_never_deletes_a_lambda_the_caller_passed_in(
        self, mock_air_hub, mock_boto3
    ):
        mock_air_hub.import_hub_content.side_effect = RuntimeError("AccessDenied")

        with pytest.raises(RuntimeError, match="AccessDenied"):
            Evaluator.create(
                name="exact-match",
                source="arn:aws:lambda:us-west-2:123456789012:function:test",
                type=REWARD_FUNCTION,
                wait=False,
                output_metrics=OUTPUT_METRICS,
            )

        mock_boto3.client.return_value.delete_function.assert_not_called()

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_name_conflict_creates_a_new_function_and_never_touches_the_existing_one(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        """The existing function may be another evaluator's: its code is never overwritten
        and it is never deleted. The suffixed function this call made is."""

        class Conflict(Exception):
            pass

        lambda_client = mock_boto3.client.return_value
        lambda_client.exceptions.ResourceConflictException = Conflict
        lambda_client.create_function.side_effect = [Conflict(), {"FunctionArn": "suffixed-arn"}]
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with patch("zipfile.ZipFile"):
            with pytest.raises(RuntimeError, match="ValidationException"):
                Evaluator.create(
                    name="scorer",
                    source="/local/path/function.py",
                    type=REWARD_FUNCTION,
                    wait=False,
                )

        first, second = lambda_client.create_function.call_args_list
        taken = first.kwargs["FunctionName"]
        assert second.kwargs["FunctionName"].startswith(taken + "-")
        assert second.kwargs["FunctionName"] != taken
        lambda_client.update_function_code.assert_not_called()
        lambda_client.update_function_configuration.assert_not_called()
        lambda_client.delete_function.assert_called_once_with(FunctionName="suffixed-arn")

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_cleanup_still_raises_the_import_error(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        lambda_client = mock_boto3.client.return_value
        lambda_client.create_function.return_value = {"FunctionArn": "new-lambda-arn"}
        lambda_client.delete_function.side_effect = RuntimeError("delete denied")
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with patch("zipfile.ZipFile"):
            with pytest.raises(RuntimeError, match="ValidationException"):
                Evaluator.create(
                    name="scorer",
                    source="/local/path/function.py",
                    type=REWARD_FUNCTION,
                    wait=False,
                )

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_each_upload_gets_its_own_s3_key(self, mock_air_hub, mock_default_bucket):
        """A new version must not overwrite the file an earlier version's Reference names."""
        mock_air_hub.upload_to_s3.return_value = "s3://test-bucket/evaluators/judge/prompt.txt"
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        # Both uploads in the same second: the timestamp alone must not be what differs.
        with patch("sagemaker.ai_registry.evaluator.datetime") as mock_datetime:
            mock_datetime.now.return_value.strftime.return_value = "20250101000000"
            for _ in range(2):
                Evaluator.create(
                    name="judge",
                    source="/local/judges/prompt.txt",
                    type=REWARD_PROMPT,
                    wait=False,
                )

        first, second = (c.args[1] for c in mock_air_hub.upload_to_s3.call_args_list)
        assert first != second
        for key in (first, second):
            assert key.startswith("evaluators/judge/")
            assert key.endswith("/prompt.txt")

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_import_deletes_the_prompt_file_this_call_uploaded(
        self, mock_air_hub, mock_default_bucket
    ):
        mock_air_hub.upload_to_s3.return_value = "s3://test-bucket/evaluators/judge/x/prompt.txt"
        mock_air_hub._default_bucket_expected_owner_args.return_value = {}
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with pytest.raises(RuntimeError, match="ValidationException"):
            Evaluator.create(
                name="judge", source="/local/judges/prompt.txt", type=REWARD_PROMPT, wait=False
            )

        mock_air_hub._s3_client.delete_object.assert_called_once_with(
            Bucket="test-bucket", Key="evaluators/judge/x/prompt.txt"
        )

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_import_never_deletes_an_s3_prompt_the_caller_passed_in(self, mock_air_hub):
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with pytest.raises(RuntimeError, match="ValidationException"):
            Evaluator.create(
                name="judge", source="s3://bucket/judges/prompt.txt", type=REWARD_PROMPT, wait=False
            )

        mock_air_hub._s3_client.delete_object.assert_not_called()

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_import_deletes_the_byoc_backup_and_lambda(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        lambda_client = mock_boto3.client.return_value
        lambda_client.create_function.return_value = {"FunctionArn": "new-lambda-arn"}
        mock_air_hub.upload_to_s3.return_value = "s3://test-bucket/evaluators/scorer/x/function.py"
        mock_air_hub._default_bucket_expected_owner_args.return_value = {
            "ExpectedBucketOwner": "123456789012"
        }
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with patch("zipfile.ZipFile"):
            with pytest.raises(RuntimeError, match="ValidationException"):
                Evaluator.create(
                    name="scorer",
                    source="/local/path/function.py",
                    type=REWARD_FUNCTION,
                    wait=False,
                )

        lambda_client.delete_function.assert_called_once_with(FunctionName="new-lambda-arn")
        mock_air_hub._s3_client.delete_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="evaluators/scorer/x/function.py",
            ExpectedBucketOwner="123456789012",
        )

    @patch("sagemaker.ai_registry.evaluator._get_default_bucket", return_value="test-bucket")
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_failed_s3_cleanup_still_raises_the_import_error(
        self, mock_air_hub, mock_boto3, mock_default_bucket
    ):
        mock_boto3.client.return_value.create_function.return_value = {"FunctionArn": "arn"}
        mock_air_hub.upload_to_s3.return_value = "s3://test-bucket/evaluators/scorer/x/function.py"
        mock_air_hub._s3_client.delete_object.side_effect = RuntimeError("delete denied")
        mock_air_hub.import_hub_content.side_effect = RuntimeError("ValidationException")

        with patch("zipfile.ZipFile"):
            with pytest.raises(RuntimeError, match="ValidationException"):
                Evaluator.create(
                    name="scorer",
                    source="/local/path/function.py",
                    type=REWARD_FUNCTION,
                    wait=False,
                )

    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_an_existing_lambda_shorter_than_timeout_seconds_is_rejected(
        self, mock_air_hub, mock_boto3
    ):
        """Lambda would stop invocations the evaluator allows, so nothing is imported."""
        lambda_client = mock_boto3.client.return_value
        lambda_client.get_function_configuration.return_value = {"Timeout": 30}
        arn = "arn:aws:lambda:us-west-2:123456789012:function:test"

        with pytest.raises(ValueError, match="times out after 30s"):
            Evaluator.create(
                name="exact-match",
                source=arn,
                type=REWARD_FUNCTION,
                wait=False,
                output_metrics=OUTPUT_METRICS,
                timeout_seconds=60,
            )

        lambda_client.get_function_configuration.assert_called_once_with(FunctionName=arn)
        mock_air_hub.import_hub_content.assert_not_called()
        lambda_client.delete_function.assert_not_called()

    @pytest.mark.parametrize("function_timeout", [60, 900])
    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_an_existing_lambda_at_least_timeout_seconds_is_accepted(
        self, mock_air_hub, mock_boto3, function_timeout
    ):
        mock_boto3.client.return_value.get_function_configuration.return_value = {
            "Timeout": function_timeout
        }
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        Evaluator.create(
            name="exact-match",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
            output_metrics=OUTPUT_METRICS,
            timeout_seconds=60,
        )

        mock_air_hub.import_hub_content.assert_called_once()

    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_an_unreadable_lambda_timeout_warns_and_imports(self, mock_air_hub, mock_boto3, caplog):
        from botocore.exceptions import ClientError

        mock_boto3.client.return_value.get_function_configuration.side_effect = ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
            "GetFunctionConfiguration",
        )
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        with caplog.at_level("WARNING", logger="sagemaker.ai_registry.evaluator"):
            Evaluator.create(
                name="exact-match",
                source="arn:aws:lambda:us-west-2:123456789012:function:test",
                type=REWARD_FUNCTION,
                wait=False,
                output_metrics=OUTPUT_METRICS,
                timeout_seconds=60,
            )

        assert "Could not read the timeout" in caplog.text
        mock_air_hub.import_hub_content.assert_called_once()

    @patch("sagemaker.ai_registry.evaluator.boto3")
    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_an_existing_lambda_is_not_read_without_timeout_seconds(self, mock_air_hub, mock_boto3):
        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        Evaluator.create(
            name="exact-match",
            source="arn:aws:lambda:us-west-2:123456789012:function:test",
            type=REWARD_FUNCTION,
            wait=False,
        )

        mock_boto3.client.return_value.get_function_configuration.assert_not_called()

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_version_passes_a_value_error_through(self, mock_air_hub):
        """An invalid field is the caller's to fix, not a generic RuntimeError."""
        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)

        with pytest.raises(ValueError, match="batch_size applies only"):
            Evaluator("accuracy-judge", "1.0.0", "arn", REWARD_PROMPT).create_version(
                "s3://bucket/judges/accuracy.txt", batch_size=5
            )

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_v2_1_create_warns_that_it_is_in_preview(self, mock_air_hub):
        from sagemaker.train.common_utils.preview import SageMakerPreviewWarning

        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        with pytest.warns(SageMakerPreviewWarning, match="output_metrics, batch_size") as caught:
            Evaluator.create(
                name="exact-match",
                source="arn:aws:lambda:us-west-2:123456789012:function:test",
                type=REWARD_FUNCTION,
                wait=False,
                output_metrics=OUTPUT_METRICS,
                batch_size=5,
            )

        # Attributed to the caller's line, not the SDK or its telemetry wrapper.
        assert [w.filename for w in caught] == [__file__]

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_create_version_warns_at_the_callers_line(self, mock_air_hub):
        """create_version reaches create through two telemetry wrappers."""
        from sagemaker.train.common_utils.preview import SageMakerPreviewWarning

        mock_air_hub.describe_hub_content.return_value = _describe_response(V2_1_JUDGE)

        with pytest.warns(SageMakerPreviewWarning) as caught:
            Evaluator("accuracy-judge", "1.0.0", "arn", REWARD_PROMPT).create_version(
                "s3://bucket/judges/accuracy.txt"
            )

        assert [w.filename for w in caught] == [__file__]

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_v2_0_create_does_not_warn(self, mock_air_hub):
        import warnings

        mock_air_hub.describe_hub_content.return_value = _describe_response({})

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            Evaluator.create(
                name="exact-match",
                source="arn:aws:lambda:us-west-2:123456789012:function:test",
                type=REWARD_FUNCTION,
                wait=False,
            )

    @patch("sagemaker.ai_registry.evaluator.AIRHub")
    def test_a_rejected_create_does_not_warn(self, mock_air_hub):
        """A call that is about to fail validation gets the error, not the warning too."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(ValueError, match="judge_models applies only"):
                Evaluator.create(
                    name="exact-match",
                    source="arn:aws:lambda:us-west-2:123456789012:function:test",
                    type=REWARD_FUNCTION,
                    wait=False,
                    judge_models=JUDGE_MODELS,
                )

    def test_the_preview_warning_is_shown_by_default_and_silenceable(self):
        import warnings

        from sagemaker.train.common_utils.preview import SageMakerPreviewWarning

        # FutureWarning is not in Python's default ignore list, unlike DeprecationWarning.
        assert issubclass(SageMakerPreviewWarning, FutureWarning)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=SageMakerPreviewWarning)
            warnings.warn("other", UserWarning)
            warnings.warn("preview", SageMakerPreviewWarning)
        assert [str(w.message) for w in caught] == ["other"]
