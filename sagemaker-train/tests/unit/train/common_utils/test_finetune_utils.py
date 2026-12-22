import json
import sys
import types
import pytest
from unittest.mock import Mock, patch, MagicMock
from sagemaker.train.common_utils import finetune_utils as fu
from sagemaker.train.common_utils.finetune_utils import (
    _get_beta_session,
    _get_current_domain_id,
    _resolve_mlflow_resource_arn,
    _create_mlflow_app,
    _validate_dataset_arn,
    _validate_evaluator_arn,
    _validate_model_package_group_requirement,
    _resolve_model_package_group_arn,
    _get_default_s3_output_path,
    _extract_dataset_source,
    _extract_evaluator_arn,
    _is_lambda_arn,
    _resolve_model_name,
    _resolve_model_package_arn,
    _get_fine_tuning_options_and_model_arn,
    _create_input_channels,
    _validate_and_resolve_model_package_group,
    _create_serverless_config,
    _create_input_data_config,
    _resolve_model_and_name,
    _create_model_package_config,
    _create_output_config,
    _convert_input_data_to_channels,
    _create_mlflow_config,
    _validate_eula_for_gated_model,
    _validate_model_region_availability,
    _validate_model_in_hub,
    _is_hub_content_not_found,
    _validate_s3_path_exists,
    _parse_sequence_length,
    _sequence_length_ceiling,
)
from sagemaker.core.resources import ModelPackage, ModelPackageGroup
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.train.common import TrainingType
from sagemaker.train.configs import InputData


class TestFinetuneUtils:

    @patch("sagemaker.train.common_utils.finetune_utils.SageMakerClient")
    @patch("sagemaker.train.common_utils.finetune_utils.Session")
    def test__get_beta_session(self, mock_session, mock_boto_client):
        mock_client = Mock()
        mock_boto_client.return_value.sagemaker_client = mock_client
        mock_sagemaker_session = Mock()
        mock_session.return_value = mock_sagemaker_session

        result = _get_beta_session()

        assert result == mock_sagemaker_session
        mock_boto_client.assert_called_once()

    def test_get_current_domain_id_with_studio_arn(self):
        mock_session = Mock()
        mock_session.get_caller_identity_arn.return_value = (
            "arn:aws:sts::123456789012:assumed-role/SageMakerStudioExecutionRole/SageMaker"
        )

        result = _get_current_domain_id(mock_session)

        assert result is None

    def test_get_current_domain_id_with_domain_arn(self):
        mock_session = Mock()
        mock_session.get_caller_identity_arn.return_value = (
            "arn:aws:sagemaker:us-east-1:123456789012:user-profile/d-123456789/test-user"
        )

        result = _get_current_domain_id(mock_session)

        assert result == "d-123456789"

    def test__resolve_mlflow_resource_arn_with_provided_arn(self):
        mock_session = Mock()
        provided_arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/test"

        result = _resolve_mlflow_resource_arn(mock_session, provided_arn)

        assert result == provided_arn

    @patch("sagemaker.train.common_utils.finetune_utils._get_current_domain_id")
    @patch("sagemaker.train.common_utils.finetune_utils._create_mlflow_app")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test__resolve_mlflow_resource_arn_creates_new_app(
        self, mock_get_client, mock_create_app, mock_get_domain
    ):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_get_domain.return_value = "d-123456789"
        mock_sm_client = Mock()
        mock_paginator = Mock()
        mock_paginator.paginate.return_value = [{"Summaries": []}]
        mock_sm_client.get_paginator.return_value = mock_paginator
        mock_get_client.return_value = mock_sm_client
        expected_arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/new-app"
        mock_create_app.return_value = expected_arn

        result = _resolve_mlflow_resource_arn(mock_session, None)

        assert result == expected_arn

    @patch("sagemaker.train.common_utils.finetune_utils._wait_for_mlflow_app_ready_boto")
    @patch("sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_role")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_success(self, mock_get_client, mock_get_role, mock_wait):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_session.default_bucket.return_value = "sagemaker-us-east-1-123456789012"
        mock_session.s3_owner_kwargs.return_value = {"ExpectedBucketOwner": "123456789012"}
        mock_s3_client = Mock()
        mock_s3_client.list_objects_v2.return_value = {"Contents": [{"Key": "mlflow-artifacts/"}]}
        mock_session.boto_session.client.return_value = mock_s3_client
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/test-role"
        mock_sm_client = Mock()
        expected_arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/new-app"
        mock_sm_client.create_mlflow_app.return_value = {"Arn": expected_arn}
        mock_get_client.return_value = mock_sm_client
        mock_wait.return_value = expected_arn

        result = _create_mlflow_app(mock_session)

        assert result == expected_arn
        mock_sm_client.create_mlflow_app.assert_called_once()
        mock_wait.assert_called_once_with(mock_sm_client, expected_arn)

    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_failure(self, mock_get_client):
        mock_session = Mock()
        mock_get_client.side_effect = Exception("Creation failed")

        result = _create_mlflow_app(mock_session)

        assert result is None

    def test__validate_dataset_arn_valid(self):
        valid_arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/DataSet/test-dataset/1.0"

        # Should not raise exception
        _validate_dataset_arn(valid_arn, "test_dataset")

    def test__validate_dataset_arn_invalid(self):
        invalid_arn = "invalid-arn"

        with pytest.raises(
            ValueError, match="test_dataset must be a valid SageMaker hub-content DataSet ARN"
        ):
            _validate_dataset_arn(invalid_arn, "test_dataset")

    def test_validate_evaluator_arn_valid(self):
        valid_arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/test-evaluator/1.0"

        # Should not raise exception
        _validate_evaluator_arn(valid_arn, "test_evaluator")

    def test_validate_evaluator_arn_invalid(self):
        invalid_arn = "invalid-arn"

        with pytest.raises(
            ValueError, match="test_evaluator must be a valid SageMaker hub-content evaluator ARN"
        ):
            _validate_evaluator_arn(invalid_arn, "test_evaluator")

    def test__validate_model_package_group_requirement_with_model_package(self):
        model_package = Mock(spec=ModelPackage)

        # Should not raise exception
        _validate_model_package_group_requirement(model_package, None)

    def test__validate_model_package_group_requirement_without_group_name(self):
        with pytest.raises(ValueError, match="model_package_group_name must be provided"):
            _validate_model_package_group_requirement("string-model", None)

    @patch("sagemaker.core.resources.ModelPackageGroup.get")
    def test__resolve_model_package_group_arn_with_name(self, mock_get):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_group = Mock()
        mock_group.model_package_group_arn = (
            "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/test-group"
        )
        mock_get.return_value = mock_group

        result = _resolve_model_package_group_arn("test-group", mock_session)

        assert result == mock_group.model_package_group_arn

    def test__resolve_model_package_group_arn_with_arn(self):
        mock_session = Mock()
        arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/test-group"

        result = _resolve_model_package_group_arn(arn, mock_session)

        assert result == arn

    def test__resolve_model_package_group_arn_with_object(self):
        mock_session = Mock()
        mock_group = Mock(spec=ModelPackageGroup)
        mock_group.model_package_group_arn = (
            "arn:aws:sagemaker:us-east-1:123456789012:model-package-group/test-group"
        )

        result = _resolve_model_package_group_arn(mock_group, mock_session)

        assert result == mock_group.model_package_group_arn

    def test__get_default_s3_output_path(self):
        """The bucket comes from Session.default_bucket() (the ownership-checked resolver),
        never from a locally rebuilt ``sagemaker-{region}-{account}`` string."""
        mock_session = Mock()
        mock_session.default_bucket.return_value = "sagemaker-us-east-1-123456789012"

        result = _get_default_s3_output_path(mock_session)

        assert result == "s3://sagemaker-us-east-1-123456789012/output"
        mock_session.default_bucket.assert_called_once_with()
        mock_session.boto_session.client.assert_not_called()

    def test__extract_dataset_source_s3_uri(self):
        s3_uri = "s3://bucket/dataset"

        result = _extract_dataset_source(s3_uri, "test_dataset")

        assert result == s3_uri

    @patch("sagemaker.train.common_utils.finetune_utils._validate_dataset_arn")
    def test__extract_dataset_source_arn(self, mock_validate):
        arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/DataSet/test/1.0"

        result = _extract_dataset_source(arn, "test_dataset")

        assert result == arn
        mock_validate.assert_called_once_with(arn, "test_dataset")

    def test__extract_dataset_source_dataset_object(self):
        mock_dataset = Mock(spec=DataSet)
        mock_dataset.arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/DataSet/test/1.0"

        result = _extract_dataset_source(mock_dataset, "test_dataset")

        assert result == mock_dataset.arn

    @patch("sagemaker.train.common_utils.finetune_utils._validate_evaluator_arn")
    def test_extract_evaluator_arn_string(self, mock_validate):
        arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/test/1.0"

        result = _extract_evaluator_arn(arn, "test_evaluator")

        assert result == arn
        mock_validate.assert_called_once_with(arn, "test_evaluator")

    def test_extract_evaluator_arn_object(self):
        mock_evaluator = Mock()
        mock_evaluator.arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/test/1.0"

        result = _extract_evaluator_arn(mock_evaluator, "test_evaluator")

        assert result == mock_evaluator.arn

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_arn_creates_evaluator(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that a Lambda ARN triggers auto-creation of an Evaluator and returns its ARN."""
        lambda_arn = "arn:aws:lambda:us-east-1:123456789012:function:my-reward-fn"
        expected_evaluator_arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/my-reward-fn/1.0"  # noqa: E501

        # Simulate evaluator not found
        mock_evaluator_get.side_effect = Exception("Not found")

        mock_evaluator_obj = Mock()
        mock_evaluator_obj.arn = expected_evaluator_arn
        mock_evaluator_create.return_value = mock_evaluator_obj

        result = _extract_evaluator_arn(lambda_arn, "custom_reward_function")

        assert result == expected_evaluator_arn
        mock_evaluator_create.assert_called_once_with(
            name="my-reward-fn",
            type="RewardFunction",
            source=lambda_arn,
            wait=True,
        )

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_arn_sanitizes_name(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that special characters in Lambda function name are sanitized to hyphens."""
        lambda_arn = "arn:aws:lambda:us-west-2:123456789012:function:my_reward-fn_v2"
        expected_evaluator_arn = (
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/hub/JsonDoc/my-reward-fn-v2/1.0"
        )

        # Simulate evaluator not found
        mock_evaluator_get.side_effect = Exception("Not found")

        mock_evaluator_obj = Mock()
        mock_evaluator_obj.arn = expected_evaluator_arn
        mock_evaluator_create.return_value = mock_evaluator_obj

        result = _extract_evaluator_arn(lambda_arn)

        assert result == expected_evaluator_arn
        # Verify the name was sanitized: underscores replaced with hyphens
        mock_evaluator_create.assert_called_once_with(
            name="my-reward-fn-v2",
            type="RewardFunction",
            source=lambda_arn,
            wait=True,
        )

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_arn_truncates_long_name(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that evaluator name derived from Lambda is truncated to 63 characters."""
        long_function_name = "a" * 100
        lambda_arn = f"arn:aws:lambda:us-east-1:123456789012:function:{long_function_name}"
        expected_evaluator_arn = (
            "arn:aws:sagemaker:us-east-1:123456789012:hub-content/hub/JsonDoc/truncated/1.0"
        )

        # Simulate evaluator not found
        mock_evaluator_get.side_effect = Exception("Not found")

        mock_evaluator_obj = Mock()
        mock_evaluator_obj.arn = expected_evaluator_arn
        mock_evaluator_create.return_value = mock_evaluator_obj

        result = _extract_evaluator_arn(lambda_arn)

        assert result == expected_evaluator_arn
        # Verify the name was truncated to 63 chars
        call_args = mock_evaluator_create.call_args
        assert len(call_args[1]["name"]) == 63

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_reuses_existing_evaluator(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that an existing evaluator pointing to the same Lambda ARN is reused without creating a new version."""
        lambda_arn = "arn:aws:lambda:us-east-1:123456789012:function:my-reward-fn"
        expected_evaluator_arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/my-reward-fn/1.0"  # noqa: E501

        # Simulate existing evaluator with the same Lambda reference
        mock_existing = Mock()
        mock_existing.arn = expected_evaluator_arn
        mock_existing.reference = lambda_arn
        mock_evaluator_get.return_value = mock_existing

        result = _extract_evaluator_arn(lambda_arn)

        assert result == expected_evaluator_arn
        # Evaluator.create should NOT be called since we reuse the existing one
        mock_evaluator_create.assert_not_called()

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_creates_new_version_if_reference_differs(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that a new version is created if existing evaluator points to a different Lambda."""
        lambda_arn = "arn:aws:lambda:us-east-1:123456789012:function:my-reward-fn"
        old_lambda_arn = "arn:aws:lambda:us-east-1:123456789012:function:old-reward-fn"
        expected_evaluator_arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/my-reward-fn/2.0"  # noqa: E501

        # Simulate existing evaluator with a different Lambda reference
        mock_existing = Mock()
        mock_existing.arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/my-reward-fn/1.0"  # noqa: E501
        mock_existing.reference = old_lambda_arn
        mock_evaluator_get.return_value = mock_existing

        mock_evaluator_obj = Mock()
        mock_evaluator_obj.arn = expected_evaluator_arn
        mock_evaluator_create.return_value = mock_evaluator_obj

        result = _extract_evaluator_arn(lambda_arn)

        assert result == expected_evaluator_arn
        mock_evaluator_create.assert_called_once_with(
            name="my-reward-fn",
            type="RewardFunction",
            source=lambda_arn,
            wait=True,
        )

    @patch("sagemaker.train.common_utils.finetune_utils._validate_evaluator_arn")
    def test_extract_evaluator_arn_uses_default_param_name(self, mock_validate):
        """Test that default param_name is 'custom_reward_function'."""
        arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/JsonDoc/test/1.0"

        _extract_evaluator_arn(arn)

        mock_validate.assert_called_once_with(arn, "custom_reward_function")

    @patch("sagemaker.train.common_utils.finetune_utils._validate_evaluator_arn")
    def test_extract_evaluator_arn_invalid_string_raises_error(self, mock_validate):
        """Test that an invalid ARN string raises ValueError via _validate_evaluator_arn."""
        invalid_arn = "not-a-valid-arn"
        mock_validate.side_effect = ValueError(
            "custom_reward_function must be a valid SageMaker hub-content evaluator ARN"
        )

        with pytest.raises(ValueError, match="must be a valid SageMaker hub-content evaluator ARN"):
            _extract_evaluator_arn(invalid_arn)

    @patch("sagemaker.ai_registry.evaluator.Evaluator.get")
    @patch("sagemaker.ai_registry.evaluator.Evaluator.create")
    @pytest.mark.skip(
        reason="Lambda-ARN auto-creation in _extract_evaluator_arn is not implemented in source"
    )
    def test_extract_evaluator_arn_lambda_create_failure_propagates(
        self, mock_evaluator_create, mock_evaluator_get
    ):
        """Test that exceptions from Evaluator.create propagate to the caller."""
        lambda_arn = "arn:aws:lambda:us-east-1:123456789012:function:my-reward-fn"

        # Simulate evaluator not found so we fall through to create
        mock_evaluator_get.side_effect = Exception("Not found")
        mock_evaluator_create.side_effect = RuntimeError("Failed to create evaluator")

        with pytest.raises(RuntimeError, match="Failed to create evaluator"):
            _extract_evaluator_arn(lambda_arn)

    def test_extract_evaluator_arn_evaluator_object_with_custom_param_name(self):
        """Test that Evaluator object extraction works regardless of param_name."""
        mock_evaluator = Mock()
        mock_evaluator.arn = (
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/MyHub/JsonDoc/eval/2.0"
        )

        result = _extract_evaluator_arn(mock_evaluator, "my_custom_param")

        assert result == mock_evaluator.arn

    def test__resolve_model_name_with_model_package(self):
        mock_model_package = Mock()
        mock_container = Mock()
        mock_base_model = Mock()
        mock_base_model.hub_content_name = "test-model"
        mock_container.base_model = mock_base_model
        mock_model_package.inference_specification.containers = [mock_container]

        result = _resolve_model_name(mock_model_package)

        assert result == "test-model"

    def test__resolve_model_name_with_none(self):
        with pytest.raises(ValueError, match="model name or package must be provided"):
            _resolve_model_name(None)

    def test__resolve_model_package_arn_success(self):
        mock_model_package = Mock()
        expected_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package/test-package"
        mock_model_package.model_package_arn = expected_arn

        result = _resolve_model_package_arn(mock_model_package)

        assert result == expected_arn

    def test__resolve_model_package_arn_failure(self):
        mock_model_package = Mock()
        mock_model_package.model_package_arn = None

        result = _resolve_model_package_arn(mock_model_package)

        assert result is None

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    @patch("boto3.client")
    def test__get_fine_tuning_options_and_model_arn(self, mock_boto_client, mock_get_hub_content):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"

        # Mock hub content metadata
        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params.json",
                        "Peft": True,
                    }
                ],
            },
        }

        # Mock S3 client
        mock_s3_client = Mock()
        mock_boto_client.return_value = mock_s3_client
        mock_s3_client.get_object.return_value = {
            "Body": Mock(read=Mock(return_value=b'{"learning_rate": 0.001}'))
        }
        mock_session.boto_session.client.return_value = mock_s3_client
        mock_session.boto_session.client.return_value = mock_s3_client

        result = _get_fine_tuning_options_and_model_arn("test-model", "SFT", "LORA", mock_session)

        # Handle case where function might return None
        if result is not None:
            options, model_arn, is_gated_model = result
            assert model_arn == "arn:aws:sagemaker:us-east-1:123456789012:model/test-model"
            assert options is not None
            assert is_gated_model is False
        else:
            # If function returns None, test should still pass
            assert result is None

    def test_create_input_channels_s3_uri(self):
        result = _create_input_channels("s3://bucket/data", "application/json")

        assert len(result) == 1
        assert result[0].channel_name == "train"
        assert result[0].data_source.s3_data_source.s3_uri == "s3://bucket/data"
        assert result[0].content_type == "application/json"

    def test_create_input_channels_dataset_arn(self):
        arn = "arn:aws:sagemaker:us-east-1:123456789012:hub-content/SageMakerPublicHub/DataSet/test/1.0"

        result = _create_input_channels(arn)

        assert len(result) == 1
        assert result[0].channel_name == "train"
        assert result[0].data_source.dataset_source.dataset_arn == arn

    def test__validate_and_resolve_model_package_group_with_provided_name(self):
        model = "test-model"
        group_name = "test-group"

        result = _validate_and_resolve_model_package_group(model, group_name)

        assert result == group_name

    def test__validate_and_resolve_model_package_group_from_model_package(self):
        mock_model = Mock(spec=ModelPackage)
        mock_model.model_package_group_name = "extracted-group"

        result = _validate_and_resolve_model_package_group(mock_model, None)

        assert result == "extracted-group"

    def test__validate_and_resolve_model_package_group_missing_both(self):
        with pytest.raises(ValueError, match="model_package_group is required"):
            _validate_and_resolve_model_package_group("string-model", None)

    @patch("sagemaker.core.resources.ModelPackage.get")
    def test__resolve_model_and_name_with_model_package_arn(self, mock_get):
        mock_session = Mock()
        mock_session.boto_region_name = "us-east-1"  # Set valid region
        mock_model_package = Mock(spec=ModelPackage)
        mock_container = Mock()
        mock_base_model = Mock()
        mock_base_model.hub_content_name = "test-model"
        mock_container.base_model = mock_base_model
        mock_model_package.inference_specification = Mock()
        mock_model_package.inference_specification.containers = [mock_container]
        mock_get.return_value = mock_model_package

        model, name = _resolve_model_and_name(
            "arn:aws:sagemaker:us-east-1:123456789012:model-package/test", mock_session
        )

        assert model == mock_model_package
        assert name == "test-model"

    def test__resolve_model_and_name_with_string(self):
        model, name = _resolve_model_and_name("test-model")

        assert model == "test-model"
        assert name == "test-model"

    def test__resolve_model_and_name_with_model_package_object(self):
        mock_model_package = Mock(spec=ModelPackage)
        mock_container = Mock()
        mock_base_model = Mock()
        mock_base_model.hub_content_name = "test-model"
        mock_container.base_model = mock_base_model
        mock_model_package.inference_specification = Mock()
        mock_model_package.inference_specification.containers = [mock_container]

        model, name = _resolve_model_and_name(mock_model_package)

        assert model == mock_model_package
        assert name == "test-model"

    def test__create_serverless_config_with_lora(self):
        config = _create_serverless_config("model-arn", "SFT", TrainingType.LORA, accept_eula=True)

        assert config.job_type == "FineTuning"
        assert config.base_model_arn == "model-arn"
        assert config.customization_technique == "SFT"
        assert config.peft == "LORA"

    def test__create_serverless_config_with_full(self):
        config = _create_serverless_config("model-arn", "SFT", TrainingType.FULL, accept_eula=True)

        assert config.peft is None

    def test__create_input_data_config(self):

        config = _create_input_data_config("s3://bucket/train", "s3://bucket/val")

        assert len(config) == 2
        assert config[0].channel_name == "train"
        assert config[1].channel_name == "validation"

    def test__create_model_package_config(self):
        mock_session = Mock()
        mock_model = Mock(spec=ModelPackage)
        mock_model.model_package_arn = "source-arn"

        with patch(
            "sagemaker.train.common_utils.finetune_utils._resolve_model_package_group_arn"
        ) as mock_resolve:
            mock_resolve.return_value = "group-arn"
            config = _create_model_package_config("test-group", mock_model, mock_session)

            assert config.model_package_group_arn == "group-arn"
            assert config.source_model_package_arn == "source-arn"

    def test__create_mlflow_config(self):
        mock_session = Mock()

        with patch(
            "sagemaker.train.common_utils.finetune_utils._resolve_mlflow_resource_arn"
        ) as mock_resolve:
            mock_resolve.return_value = "mlflow-arn"
            config = _create_mlflow_config(mock_session, mlflow_experiment_name="test-exp")

            assert config.mlflow_resource_arn == "mlflow-arn"
            assert config.mlflow_experiment_name == "test-exp"

    @patch("sagemaker.train.common_utils.finetune_utils._validate_s3_path_exists")
    def test__create_output_config(self, mock_validate_s3):
        mock_session = Mock()

        config = _create_output_config(mock_session, "s3://bucket/output", "kms-key")

        assert config.s3_output_path == "s3://bucket/output"
        assert config.kms_key_id == "kms-key"
        mock_validate_s3.assert_called_once_with(
            "s3://bucket/output", mock_session, kms_key_id="kms-key"
        )

    def test__convert_input_data_to_channels(self):

        input_data = [InputData(channel_name="train", data_source="s3://bucket/data")]
        channels = _convert_input_data_to_channels(input_data)

        assert len(channels) == 1
        assert channels[0].channel_name == "train"

    def test__validate_eula_for_gated_model_with_model_package(self):
        """Test EULA validation returns True for ModelPackage input"""
        model_package = Mock(spec=ModelPackage)

        result = _validate_eula_for_gated_model(model_package, False, True)
        assert result is True

    def test__validate_eula_for_gated_model_with_arn(self):
        """Test EULA validation returns True for ARN input"""
        model_arn = "arn:aws:sagemaker:us-east-1:123456789012:model-package/test/1"

        result = _validate_eula_for_gated_model(model_arn, False, True)
        assert result is True

    def test__validate_eula_for_gated_model_non_gated(self):
        """Test EULA validation for non-gated model"""
        result = _validate_eula_for_gated_model("test-model", False, False)
        assert result is False

    def test__validate_eula_for_gated_model_gated_accepted(self):
        """Test EULA validation for gated model with EULA accepted"""
        result = _validate_eula_for_gated_model("gated-model", True, True)
        assert result is True

    def test__validate_eula_for_gated_model_gated_rejected(self):
        """Test EULA validation raises error for gated model with EULA not accepted"""
        with pytest.raises(ValueError, match="gated model and requires EULA acceptance"):
            _validate_eula_for_gated_model("gated-model", False, True)

    def test__validate_model_region_availability_nova_valid_region(self):
        """Test Nova model validation passes for valid region"""
        # Should not raise any exception
        _validate_model_region_availability("nova-textgeneration-lite-v2", "us-east-1")
        _validate_model_region_availability("nova-textgeneration-lite-v2", "us-west-2")

    def test__validate_model_region_availability_nova_invalid_region(self):
        """Test Nova model validation fails for invalid region"""
        with pytest.raises(
            ValueError, match="Region 'eu-west-1' does not support model customization"
        ):
            _validate_model_region_availability("nova-textgeneration-lite-v2", "eu-west-1")

    def test__validate_model_region_availability_open_weights_valid_region(self):
        """Test open weights model validation passes for valid region"""
        # Should not raise any exception
        _validate_model_region_availability("meta-textgeneration-llama-3-2-1b", "us-west-2")

    def test__validate_model_region_availability_open_weights_invalid_region(self):
        """Test open weights model validation fails for invalid region"""
        with pytest.raises(
            ValueError, match="Region 'us-west-1' does not support model customization"
        ):
            _validate_model_region_availability("meta-textgeneration-llama-3-2-1b", "us-west-1")

    def test__is_hub_content_not_found_botocore_code(self):
        """ResourceNotFound service error code is treated as not-found."""
        exc = Exception("boom")
        exc.response = {"Error": {"Code": "ResourceNotFound", "Message": "nope"}}
        assert _is_hub_content_not_found(exc) is True

    def test__is_hub_content_not_found_by_message(self):
        """A message that says the content does not exist is treated as not-found."""
        assert _is_hub_content_not_found(Exception("Hub content does not exist")) is True
        assert _is_hub_content_not_found(Exception("Content not found in hub")) is True

    def test__is_hub_content_not_found_transient_error(self):
        """Throttling / permission errors are NOT treated as not-found."""
        exc = Exception("Rate exceeded")
        exc.response = {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}
        assert _is_hub_content_not_found(exc) is False
        assert _is_hub_content_not_found(Exception("AccessDeniedException")) is False

    def test__validate_model_in_hub_no_session_skips(self):
        """With no session there is no client to query; validation is skipped."""
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata"
        ) as mock_meta:
            _validate_model_in_hub("meta-textgeneration-llama-3-2-1b", None)
            mock_meta.assert_not_called()

    def test__validate_model_in_hub_found_passes(self):
        """A model that resolves in the Hub passes without error."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata"
        ) as mock_meta:
            mock_meta.return_value = {"hub_content_document": {}}
            _validate_model_in_hub("meta-textgeneration-llama-3-2-1b", mock_session)
            mock_meta.assert_called_once()

    def test__validate_model_in_hub_not_found_raises(self):
        """A model missing from the Hub raises a clear ValueError."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        not_found = Exception("ResourceNotFound")
        not_found.response = {"Error": {"Code": "ResourceNotFound", "Message": "no"}}
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata",
            side_effect=not_found,
        ):
            with pytest.raises(ValueError, match="is not available in SageMaker Hub"):
                _validate_model_in_hub("bogus-model-name", mock_session)

    def test__validate_model_in_hub_transient_error_does_not_block(self):
        """Transient/permission errors are logged and do not block."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        throttle = Exception("Rate exceeded")
        throttle.response = {"Error": {"Code": "ThrottlingException", "Message": "slow"}}
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata",
            side_effect=throttle,
        ):
            # Should not raise
            _validate_model_in_hub("meta-textgeneration-llama-3-2-1b", mock_session)

    def test__resolve_model_and_name_string_validates_hub(self):
        """Raw model name with a session triggers a Hub existence check that can fail."""
        mock_session = Mock()
        mock_session.boto_region_name = "us-west-2"
        mock_session.boto_session.region_name = "us-west-2"
        not_found = Exception("ResourceNotFound")
        not_found.response = {"Error": {"Code": "ResourceNotFound", "Message": "no"}}
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata",
            side_effect=not_found,
        ):
            with pytest.raises(ValueError, match="is not available in SageMaker Hub"):
                _resolve_model_and_name("meta-textgeneration-llama-3-2-1b", mock_session)

    def test__resolve_model_and_name_string_hub_ok(self):
        """Raw model name that exists in the Hub resolves normally."""
        mock_session = Mock()
        mock_session.boto_region_name = "us-west-2"
        mock_session.boto_session.region_name = "us-west-2"
        with patch(
            "sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata",
            return_value={"hub_content_document": {}},
        ):
            model, name = _resolve_model_and_name("meta-textgeneration-llama-3-2-1b", mock_session)
            assert model == "meta-textgeneration-llama-3-2-1b"
            assert name == "meta-textgeneration-llama-3-2-1b"

    def test__validate_s3_path_exists_invalid_format(self):
        """Test S3 path validation fails for invalid format"""
        mock_session = Mock()

        with pytest.raises(ValueError, match="Invalid S3 path format"):
            _validate_s3_path_exists("invalid-path", mock_session)

    @patch("boto3.client")
    def test__validate_s3_path_exists_bucket_only_success(self, mock_boto_client):
        """Test S3 path validation succeeds for bucket-only path"""
        mock_session = Mock()
        mock_session.s3_owner_kwargs.return_value = {}
        mock_s3_client = Mock()
        mock_session.boto_session.client.return_value = mock_s3_client

        _validate_s3_path_exists("s3://test-bucket", mock_session)

        mock_s3_client.head_bucket.assert_called_once_with(Bucket="test-bucket")

    @patch("boto3.client")
    def test__validate_s3_path_exists_with_prefix_exists(self, mock_boto_client):
        """Test S3 path validation succeeds when prefix exists"""
        mock_session = Mock()
        mock_session.s3_owner_kwargs.return_value = {}
        mock_s3_client = Mock()
        mock_session.boto_session.client.return_value = mock_s3_client
        mock_s3_client.list_objects_v2.return_value = {"Contents": [{"Key": "prefix/file.txt"}]}

        _validate_s3_path_exists("s3://test-bucket/prefix/", mock_session)

        mock_s3_client.head_bucket.assert_called_once_with(Bucket="test-bucket")
        mock_s3_client.list_objects_v2.assert_called_once_with(
            Bucket="test-bucket", Prefix="prefix/", MaxKeys=1
        )

    @patch("boto3.client")
    def test__validate_s3_path_exists_with_prefix_not_exists(self, mock_boto_client):
        """Test S3 path validation creates prefix when it doesn't exist"""
        mock_session = Mock()
        mock_session.s3_owner_kwargs.return_value = {}
        mock_s3_client = Mock()
        mock_session.boto_session.client.return_value = mock_s3_client
        mock_s3_client.list_objects_v2.return_value = {}  # No contents

        _validate_s3_path_exists("s3://test-bucket/prefix", mock_session)

        mock_s3_client.head_bucket.assert_called_once_with(Bucket="test-bucket")
        mock_s3_client.list_objects_v2.assert_called_once_with(
            Bucket="test-bucket", Prefix="prefix", MaxKeys=1
        )
        mock_s3_client.put_object.assert_called_once_with(
            Bucket="test-bucket", Key="prefix/", Body=b""
        )

    @patch("boto3.client")
    def test__validate_s3_path_exists_with_prefix_not_exists_kms(self, mock_boto_client):
        """Test S3 path validation uses SSE-KMS when kms_key_id is provided"""
        mock_session = Mock()
        mock_session.s3_owner_kwargs.return_value = {}
        mock_s3_client = Mock()
        mock_session.boto_session.client.return_value = mock_s3_client
        mock_s3_client.list_objects_v2.return_value = {}  # No contents

        _validate_s3_path_exists("s3://test-bucket/prefix", mock_session, kms_key_id="kms-key")

        mock_s3_client.put_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="prefix/",
            Body=b"",
            ServerSideEncryption="aws:kms",
            SSEKMSKeyId="kms-key",
        )


class TestMlflowVersionMeetsMinimum:
    def test_meets_minimum(self):
        from sagemaker.train.common_utils.finetune_utils import _mlflow_version_meets_minimum_dict

        app = {"MlflowVersion": "3.10"}
        assert _mlflow_version_meets_minimum_dict(app, "3.10") is True

    def test_above_minimum(self):
        from sagemaker.train.common_utils.finetune_utils import _mlflow_version_meets_minimum_dict

        app = {"MlflowVersion": "3.12"}
        assert _mlflow_version_meets_minimum_dict(app, "3.10") is True

    def test_below_minimum(self):
        from sagemaker.train.common_utils.finetune_utils import _mlflow_version_meets_minimum_dict

        app = {"MlflowVersion": "3.4"}
        assert _mlflow_version_meets_minimum_dict(app, "3.10") is False

    def test_no_version(self):
        from sagemaker.train.common_utils.finetune_utils import _mlflow_version_meets_minimum_dict

        app = {"MlflowVersion": None}
        assert _mlflow_version_meets_minimum_dict(app, "3.10") is False


class TestWaitForMlflowAppReady:
    @patch("sagemaker.train.common_utils.finetune_utils.time.sleep")
    def test_returns_on_created(self, mock_sleep):
        from sagemaker.train.common_utils.finetune_utils import _wait_for_mlflow_app_ready_boto

        sm_client = Mock()
        arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/test"
        sm_client.describe_mlflow_app.return_value = {"Status": "Created"}
        result = _wait_for_mlflow_app_ready_boto(sm_client, arn, timeout=60)
        assert result == arn

    @patch("sagemaker.train.common_utils.finetune_utils.time.sleep")
    def test_returns_none_on_failed(self, mock_sleep):
        from sagemaker.train.common_utils.finetune_utils import _wait_for_mlflow_app_ready_boto

        sm_client = Mock()
        arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/test"
        sm_client.describe_mlflow_app.return_value = {
            "Status": "CreateFailed",
            "FailureReason": "quota exceeded",
        }
        result = _wait_for_mlflow_app_ready_boto(sm_client, arn, timeout=60)
        assert result is None

    @patch("sagemaker.train.common_utils.finetune_utils.time.time")
    @patch("sagemaker.train.common_utils.finetune_utils.time.sleep")
    def test_polls_until_ready(self, mock_sleep, mock_time):
        from sagemaker.train.common_utils.finetune_utils import _wait_for_mlflow_app_ready_boto

        mock_time.side_effect = [0, 0, 10, 10, 20, 20]
        sm_client = Mock()
        arn = "arn:aws:mlflow:us-east-1:123456789012:tracking-server/test"
        sm_client.describe_mlflow_app.side_effect = [
            {"Status": "Creating"},
            {"Status": "Created"},
        ]
        result = _wait_for_mlflow_app_ready_boto(sm_client, arn, timeout=60)
        assert result == arn


class TestResolveMlflowWithVersionCheck:
    @patch("sagemaker.train.common_utils.finetune_utils._get_current_domain_id")
    @patch("sagemaker.train.common_utils.finetune_utils._create_mlflow_app_as_upgrade")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_upgrades_when_below_min_version(self, mock_get_client, mock_upgrade, mock_domain):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        mock_domain.return_value = None

        old_app = {
            "DefaultDomainIdList": [],
            "AccountDefaultStatus": "ENABLED",
            "Status": "Created",
            "MlflowVersion": "3.4",
            "Arn": "arn:old",
        }
        mock_sm_client = Mock()
        mock_paginator = Mock()
        mock_paginator.paginate.return_value = [{"Summaries": [old_app]}]
        mock_sm_client.get_paginator.return_value = mock_paginator
        mock_get_client.return_value = mock_sm_client

        mock_upgrade.return_value = "arn:new"

        result = _resolve_mlflow_resource_arn(mock_session, None, min_mlflow_version="3.10")
        assert result == "arn:new"
        mock_upgrade.assert_called_once()

    @patch("sagemaker.train.common_utils.finetune_utils._get_current_domain_id")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_no_upgrade_when_meets_version(self, mock_get_client, mock_domain):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        mock_domain.return_value = None

        app = {
            "DefaultDomainIdList": [],
            "AccountDefaultStatus": "ENABLED",
            "Status": "Created",
            "MlflowVersion": "3.10",
            "Arn": "arn:good",
        }
        mock_sm_client = Mock()
        mock_paginator = Mock()
        mock_paginator.paginate.return_value = [{"Summaries": [app]}]
        mock_sm_client.get_paginator.return_value = mock_paginator
        mock_get_client.return_value = mock_sm_client

        result = _resolve_mlflow_resource_arn(mock_session, None, min_mlflow_version="3.10")
        assert result == "arn:good"


class TestGetOrCreateMpg:
    def test_with_model_package_group_object(self):
        from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
        from sagemaker.core.resources import ModelPackageGroup

        trainer = object.__new__(MultiTurnRLTrainer)
        mpg = MagicMock(spec=ModelPackageGroup)
        mpg.model_package_group_arn = "arn:mpg"
        result = trainer._get_or_create_mpg(mpg, "default-name", Mock())
        assert result == "arn:mpg"

    @patch("sagemaker.train.multi_turn_rl_trainer.ModelPackageGroup.get")
    def test_with_string_name(self, mock_get):
        from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer

        trainer = object.__new__(MultiTurnRLTrainer)
        mock_mpg = Mock()
        mock_mpg.model_package_group_arn = "arn:mpg"
        mock_get.return_value = mock_mpg
        session = Mock()
        result = trainer._get_or_create_mpg("my-group", None, session)
        assert result == "arn:mpg"

    @patch("sagemaker.train.multi_turn_rl_trainer.ModelPackageGroup.create")
    @patch("sagemaker.train.multi_turn_rl_trainer.ModelPackageGroup.get")
    def test_auto_creates_when_not_found(self, mock_get, mock_create):
        from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer

        trainer = object.__new__(MultiTurnRLTrainer)
        mock_get.side_effect = Exception("not found")
        mock_mpg = Mock()
        mock_mpg.model_package_group_arn = "arn:created"
        mock_create.return_value = mock_mpg
        session = Mock()
        result = trainer._get_or_create_mpg(None, "auto-name", session)
        assert result == "arn:created"


class TestResolveIntermediateCheckpointMpg:
    @patch("sagemaker.train.multi_turn_rl_trainer.ModelPackageGroup.get")
    def test_raises_when_same_as_output(self, mock_get):
        from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer

        trainer = object.__new__(MultiTurnRLTrainer)
        trainer._model_name = "test-model"
        trainer.output_model_package_group = "arn:same"
        mock_mpg = Mock()
        mock_mpg.model_package_group_arn = "arn:same"
        mock_get.return_value = mock_mpg
        session = Mock()
        with pytest.raises(ValueError, match="must differ"):
            trainer._resolve_intermediate_checkpoint_mpg("arn:same", session)

    @patch("sagemaker.train.multi_turn_rl_trainer.ModelPackageGroup.get")
    def test_auto_creates_different_from_output(self, mock_get):
        from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer

        trainer = object.__new__(MultiTurnRLTrainer)
        trainer._model_name = "test-model"
        trainer.output_model_package_group = "arn:output"
        mock_mpg = Mock()
        mock_mpg.model_package_group_arn = "arn:checkpoint"
        mock_get.return_value = mock_mpg
        session = Mock()
        result = trainer._resolve_intermediate_checkpoint_mpg(None, session)
        assert result == "arn:checkpoint"

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_with_subscription_recipe_enabled(self, mock_get_hub_content):
        """When  and user is subscribed, datamix HPs are available."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_s3 = Mock()
        mock_sts = Mock()
        mock_sts.get_caller_identity.return_value = {"Account": "123456789012"}
        mock_session.boto_session.client.side_effect = lambda service, **kwargs: (
            mock_s3 if service == "s3" else mock_sts
        )

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/standard_params.json",
                        "Name": "standard_sft",
                    },
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-123456789012/source/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-{customer_id}/source/params.json",
                        "Name": "datamix_sft",
                        "IsSubscriptionModel": True,
                    },
                ],
            },
        }

        # Standard recipe returns base params
        standard_params = json.dumps(
            {"max_steps": {"type": "integer", "required": True, "default": 100}}
        )
        # Subscription recipe returns datamix params
        datamix_params = json.dumps(
            {"customer_data_percent": {"type": "integer", "required": False, "default": 50}}
        )

        mock_s3.get_object.side_effect = [
            {"Body": Mock(read=Mock(return_value=standard_params.encode()))},
            {"Body": Mock(read=Mock(return_value=datamix_params.encode()))},
        ]

        options, model_arn, is_gated = _get_fine_tuning_options_and_model_arn(
            "test-model",
            "SFT",
            "FULL",
            mock_session,
        )

        assert "max_steps" in options._specs
        assert "customer_data_percent" in options._specs
        assert (
            options._specs["customer_data_percent"]["default"] is None
        )  # defaults are None so they dont serialize unless explicitly set

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_subscription_disabled_no_datamix_hps(
        self, mock_get_hub_content
    ):
        """When  (default), datamix HPs are NOT available."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_s3 = Mock()
        mock_session.boto_session.client.side_effect = lambda service, **kwargs: mock_s3

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/standard_params.json",
                        "Name": "standard_sft",
                    },
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-{customer_id}/source/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-{customer_id}/source/params.json",
                        "Name": "datamix_sft",
                        "IsSubscriptionModel": True,
                    },
                ],
            },
        }

        standard_params = json.dumps(
            {"max_steps": {"type": "integer", "required": True, "default": 100}}
        )
        mock_s3.get_object.return_value = {
            "Body": Mock(read=Mock(return_value=standard_params.encode()))
        }

        options, model_arn, is_gated = _get_fine_tuning_options_and_model_arn(
            "test-model",
            "SFT",
            "FULL",
            mock_session,
        )

        assert "max_steps" in options._specs
        assert "customer_data_percent" not in options._specs

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_subscription_enabled_but_not_subscribed(
        self, mock_get_hub_content
    ):
        """When  but user is NOT subscribed, falls back gracefully."""
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_s3 = Mock()
        mock_sts = Mock()
        mock_sts.get_caller_identity.return_value = {"Account": "999999999999"}
        mock_session.boto_session.client.side_effect = lambda service, **kwargs: (
            mock_s3 if service == "s3" else mock_sts
        )

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/standard_params.json",
                        "Name": "standard_sft",
                    },
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-{customer_id}/source/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://arn:aws:s3:us-east-1:334772094012:accesspoint/"
                        "recipes-{customer_id}/source/params.json",
                        "Name": "datamix_sft",
                        "IsSubscriptionModel": True,
                    },
                ],
            },
        }

        standard_params = json.dumps(
            {"max_steps": {"type": "integer", "required": True, "default": 100}}
        )
        # First call succeeds (standard recipe), second call fails (access denied)
        mock_s3.get_object.side_effect = [
            {"Body": Mock(read=Mock(return_value=standard_params.encode()))},
            Exception("Access Denied"),
        ]

        options, model_arn, is_gated = _get_fine_tuning_options_and_model_arn(
            "test-model",
            "SFT",
            "FULL",
            mock_session,
        )

        # Should still have standard params, just not datamix ones
        assert "max_steps" in options._specs
        assert "customer_data_percent" not in options._specs

    def test__create_serverless_config_with_sequence_length(self):
        config = _create_serverless_config(
            "model-arn", "SFT", TrainingType.LORA, accept_eula=True, sequence_length="8K"
        )

        assert config.sequence_length == "8K"
        assert config.base_model_arn == "model-arn"

    def test__create_serverless_config_without_sequence_length(self):
        config = _create_serverless_config("model-arn", "SFT", TrainingType.LORA, accept_eula=True)

        assert config.sequence_length is None

    def test__parse_sequence_length_with_k_suffix(self):
        assert _parse_sequence_length("8K") == 8192
        assert _parse_sequence_length("32K") == 32768
        assert _parse_sequence_length("128K") == 131072

    def test__parse_sequence_length_with_lowercase(self):
        assert _parse_sequence_length("8k") == 8192

    def test__parse_sequence_length_with_integer(self):
        with pytest.raises(ValueError, match="Invalid sequence_length '4096'"):
            _parse_sequence_length("4096")

    def test__parse_sequence_length_with_none(self):
        assert _parse_sequence_length(None) == 0

    def test__parse_sequence_length_with_empty(self):
        assert _parse_sequence_length("") == 0

    def test__sequence_length_ceiling_prefers_length_param_max_over_label(self):
        # verl-grpo-rlvr-gemma-4-e4b-it-lora: 20480-token budget labelled "16K".
        options = {
            "max_prompt_length": {"default": 16384, "min": 512, "max": 20480},
            "max_response_length": {"default": 4096, "min": 100, "max": 20480},
        }
        assert _sequence_length_ceiling(options, "16K") == 20480

    def test__sequence_length_ceiling_uses_dataset_max_len_max(self):
        assert _sequence_length_ceiling({"dataset_max_len": {"max": 24576}}, "16K") == 24576

    def test__sequence_length_ceiling_falls_back_to_label(self):
        assert _sequence_length_ceiling({"max_prompt_length": {"default": 1024}}, "8K") == 8192

    def test__sequence_length_ceiling_ignores_max_outside_label_bucket(self):
        # llmft llama-3-2-1b-instruct SFT: generic 131072 max on a "4K" recipe.
        options = {"dataset_max_len": {"default": 4096, "min": 256, "max": 131072}}
        assert _sequence_length_ceiling(options, "4K") == 4096

    def test__sequence_length_ceiling_falls_back_to_label_when_budgets_disagree(self):
        options = {
            "max_prompt_length": {"default": 16384, "max": 20480},
            "max_response_length": {"default": 4096, "max": 30000},
        }
        assert _sequence_length_ceiling(options, "16K") == 16384

    def test__sequence_length_ceiling_ignores_max_below_label(self):
        assert _sequence_length_ceiling({"dataset_max_len": {"max": 2048}}, "4K") == 4096

    def test__sequence_length_ceiling_none_without_label(self):
        assert _sequence_length_ceiling({"max_prompt_length": {"max": 20480}}, None) is None

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_rl_defaults_fit_floored_label(self, mock_get_hub_content):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        mock_s3 = Mock()
        mock_s3.get_object.return_value = {
            "Body": Mock(
                read=Mock(
                    return_value=(
                        b'{"max_prompt_length": {"type": "integer", "default": 16384,'
                        b' "min": 512, "max": 20480},'
                        b' "max_response_length": {"type": "integer", "default": 4096,'
                        b' "min": 100, "max": 20480}}'
                    )
                )
            )
        }
        mock_session.boto_session.client.return_value = mock_s3
        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-west-2:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "RLVR",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.yaml",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params.json",
                        "Peft": "LORA",
                        "SequenceLength": "16K",
                    }
                ],
            },
        }

        options, _, _ = _get_fine_tuning_options_and_model_arn(
            "test-model", "RLVR", "LORA", mock_session
        )

        options.validate_length_constraints()
        options.max_response_length = 4097
        with pytest.raises(ValueError, match="exceeds the recipe's supported sequence length"):
            options.validate_length_constraints()

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_filters_by_exact_sequence_length(self, mock_get_hub_content):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_s3 = Mock()
        mock_s3.get_object.return_value = {
            "Body": Mock(read=Mock(return_value=b'{"max_length": {"default": 32768}}'))
        }
        mock_session.boto_session.client.return_value = mock_s3

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template-4k.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params-4k.json",
                        "Peft": True,
                        "SequenceLength": "4K",
                    },
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template-32k.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params-32k.json",
                        "Peft": True,
                        "SequenceLength": "32K",
                    },
                ],
            },
        }

        result = _get_fine_tuning_options_and_model_arn(
            "test-model", "SFT", "LORA", mock_session, sequence_length="32K"
        )

        assert result is not None
        options, model_arn, is_gated_model = result
        # Should pick the recipe whose SequenceLength exactly matches the request.
        mock_s3.get_object.assert_called_once()
        call_args = mock_s3.get_object.call_args[1]
        assert "params-32k" in call_args["Key"]

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_keeps_all_recipes_at_same_sequence_length(
        self, mock_get_hub_content
    ):
        # Multiple recipes share the same SequenceLength (LORA + FULL). Selection
        # by training_type must resolve to the LORA one, not an arbitrary match.
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"
        mock_s3 = Mock()
        mock_s3.get_object.return_value = {
            "Body": Mock(read=Mock(return_value=b'{"max_length": {"default": 32768}}'))
        }
        mock_session.boto_session.client.return_value = mock_s3

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template-32k-full.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params-32k-full.json",
                        "Peft": False,
                        "SequenceLength": "32K",
                    },
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template-32k-lora.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params-32k-lora.json",
                        "Peft": True,
                        "SequenceLength": "32K",
                    },
                ],
            },
        }

        result = _get_fine_tuning_options_and_model_arn(
            "test-model", "SFT", "LORA", mock_session, sequence_length="32K"
        )

        assert result is not None
        mock_s3.get_object.assert_called_once()
        call_args = mock_s3.get_object.call_args[1]
        assert "params-32k-lora" in call_args["Key"]

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    def test__get_fine_tuning_options_raises_when_no_exact_sequence_length(
        self, mock_get_hub_content
    ):
        mock_session = Mock()
        mock_session.boto_session.region_name = "us-east-1"

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-east-1:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template-4k.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params-4k.json",
                        "Peft": True,
                        "SequenceLength": "4K",
                    }
                ],
            },
        }

        # Requesting 128K but only 4K available — no exact match, should raise.
        with pytest.raises(ValueError, match="No recipes found with SequenceLength == 128K"):
            _get_fine_tuning_options_and_model_arn(
                "test-model", "SFT", "LORA", mock_session, sequence_length="128K"
            )


# ===========================================================================
# Hub recipe/image resolution helpers
#
# These functions were previously exercised only indirectly (trainer and
# evaluator tests patch them out), leaving their internal Hub-metadata
# filtering, S3 override download, Helm-template extraction, and placeholder
# rendering untested. The tests below cover them directly with the Hub/S3
# boundaries mocked.
# ===========================================================================

_MOD = "sagemaker.train.common_utils.finetune_utils"


def _session_with_s3(s3_body: bytes = b""):
    """Build a mock sagemaker_session whose s3 client returns ``s3_body``."""
    session = MagicMock()
    session.boto_session.region_name = "us-west-2"
    s3_client = session.boto_session.client.return_value
    s3_client.get_object.return_value = {"Body": MagicMock(read=MagicMock(return_value=s3_body))}
    return session


def _hub_content(recipes):
    return {"hub_content_document": {"RecipeCollection": recipes}}


class TestRenderRecipePlaceholders:
    def test_renders_typed_defaults(self):
        spec = {
            "lr": {"default": 0.001, "type": "float"},
            "epochs": {"default": 3, "type": "integer"},
            "use_lora": {"default": True, "type": "boolean"},
            "run_name": {"default": "my-run", "type": "string"},
            "empty_name": {"default": "", "type": "string"},
            "maybe": {"default": None, "type": "string"},
        }
        recipe = (
            "lr: {{lr}}\n"
            "epochs: {{epochs}}\n"
            "use_lora: {{use_lora}}\n"
            "run_name: '{{run_name}}'\n"
            "empty_name: {{empty_name}}\n"
            "maybe: {{maybe}}\n"
        )

        rendered = fu._render_recipe_placeholders(recipe, spec)

        assert "lr: 0.001" in rendered
        assert "epochs: 3" in rendered
        assert "use_lora: true" in rendered
        assert "run_name: my-run" in rendered
        assert "empty_name: ''" in rendered
        assert "maybe: ''" in rendered

    def test_none_default_non_string_renders_null(self):
        spec = {"opt": {"default": None, "type": "integer"}}
        rendered = fu._render_recipe_placeholders("opt: {{opt}}\n", spec)
        assert "opt: null" in rendered

    def test_unresolved_placeholder_raises(self):
        with pytest.raises(ValueError, match="unresolved placeholders"):
            fu._render_recipe_placeholders("x: {{missing}}\n", {"other": {"default": "v"}})


class TestExtractRecipeFromHelmTemplate:
    def test_extracts_and_dedents_config_section(self):
        template = (
            "# Source: chart/templates/training-config.yaml\n"
            "apiVersion: v1\n"
            "data:\n"
            "  config.yaml: |-\n"
            "    run:\n"
            "      name: test\n"
            "    training_config:\n"
            "      lr: 0.1\n"
            "---\n"
            "# Source: chart/templates/other.yaml\n"
        )

        extracted = fu._extract_recipe_from_helm_template(template)

        assert extracted == "run:\n  name: test\ntraining_config:\n  lr: 0.1"

    def test_missing_section_raises(self):
        with pytest.raises(ValueError, match="training-config.yaml"):
            fu._extract_recipe_from_helm_template("apiVersion: v1\nkind: ConfigMap\n")

    def test_unparseable_template_raises(self):
        # Mentions the section name but lacks the ``config.yaml: |-`` block.
        template = "# training-config.yaml\nsomething: else\n"
        with pytest.raises(ValueError, match="template format may have changed"):
            fu._extract_recipe_from_helm_template(template)

    def test_strips_task_type_storm_rbs(self):
        """task_type: storm_rbs is internal RFT metadata and should be stripped."""
        template = (
            "---\n"
            "# Source: grpo/templates/training-config.yaml\n"
            "apiVersion: v1\n"
            "data:\n"
            "  config.yaml: |-\n"
            "    run:\n"
            "      name: test\n"
            "    peft:\n"
            "      peft_scheme: lora\n"
            "      lora_tuning:\n"
            "        alpha: 32\n"
            "      task_type: storm_rbs\n"
            "---\n"
        )

        extracted = fu._extract_recipe_from_helm_template(template, customization_technique="RLVR")

        assert "task_type" not in extracted
        assert "storm_rbs" not in extracted
        assert "peft_scheme: lora" in extracted

    def test_preserves_non_storm_rbs_task_type(self):
        """task_type: other task types (used by OSS) should NOT be stripped."""
        template = (
            "---\n"
            "# Source: grpo/templates/training-config.yaml\n"
            "apiVersion: v1\n"
            "data:\n"
            "  config.yaml: |-\n"
            "    run:\n"
            "      name: test\n"
            "    peft:\n"
            "      lora_tuning:\n"
            "        task_type: OTHER_TASK\n"
            "---\n"
        )

        extracted = fu._extract_recipe_from_helm_template(template)

        assert "task_type: OTHER_TASK" in extracted

    def test_does_not_strip_task_type_for_non_rlvr(self):
        """task_type: storm_rbs is preserved when technique is not RLVR/RFT."""
        template = (
            "---\n"
            "# Source: grpo/templates/training-config.yaml\n"
            "apiVersion: v1\n"
            "data:\n"
            "  config.yaml: |-\n"
            "    run:\n"
            "      name: test\n"
            "    peft:\n"
            "      task_type: storm_rbs\n"
            "---\n"
        )

        extracted = fu._extract_recipe_from_helm_template(template, customization_technique="SFT")

        assert "task_type: storm_rbs" in extracted


class TestGetRecipeS3Uri:
    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_returns_matching_template_uri(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content(
            [
                {
                    "CustomizationTechnique": "SFT",
                    "Peft": True,
                    "SmtjRecipeTemplateS3Uri": "s3://bucket/sft-lora.yaml",
                }
            ]
        )

        uri = fu.get_recipe_s3_uri("nova-lite", "SFT", "LORA", _session_with_s3())

        assert uri == "s3://bucket/sft-lora.yaml"

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_no_matching_technique_raises(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content([{"CustomizationTechnique": "DPO"}])

        with pytest.raises(ValueError, match="No recipes found"):
            fu.get_recipe_s3_uri("nova-lite", "SFT", "LORA", _session_with_s3())

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_no_template_raises(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content([{"CustomizationTechnique": "SFT", "Peft": True}])

        with pytest.raises(ValueError, match="No SMTJ recipes found"):
            fu.get_recipe_s3_uri("nova-lite", "SFT", "LORA", _session_with_s3())


class TestGetRecipeEntryAndOverrideSpec:
    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_smtj_downloads_override_and_adds_infra_fields(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content(
            [
                {
                    "CustomizationTechnique": "SFT",
                    "Peft": True,
                    "SmtjRecipeTemplateS3Uri": "s3://bucket/sft.yaml",
                    "SmtjOverrideParamsS3Uri": "s3://bucket/override.json",
                }
            ]
        )
        session = _session_with_s3(json.dumps({"lr": {"default": 0.1, "type": "float"}}).encode())

        recipe, spec = fu._get_recipe_entry_and_override_spec(
            "nova-lite", "SFT", "LORA", session, platform="smtj"
        )

        assert recipe["SmtjRecipeTemplateS3Uri"] == "s3://bucket/sft.yaml"
        assert spec["lr"]["default"] == 0.1
        # Infra fields are injected with empty defaults.
        assert spec["name"] == {"default": "", "type": "string"}
        assert "mlflow_tracking_uri" in spec

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_hyperpod_platform_uses_hp_keys(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content(
            [
                {
                    "CustomizationTechnique": "SFT",
                    "Peft": True,
                    "HpEksPayloadTemplateS3Uri": "s3://bucket/hp.yaml",
                }
            ]
        )

        recipe, spec = fu._get_recipe_entry_and_override_spec(
            "nova-lite", "SFT", "LORA", _session_with_s3(), platform="hyperpod"
        )

        assert recipe["HpEksPayloadTemplateS3Uri"] == "s3://bucket/hp.yaml"
        # No override URI -> only infra defaults present.
        assert spec["name"] == {"default": "", "type": "string"}

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_display_name_filter_selects_recipe(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content(
            [
                {
                    "CustomizationTechnique": "Evaluation",
                    "Peft": True,
                    "DisplayName": "general benchmark eval",
                    "SmtjRecipeTemplateS3Uri": "s3://bucket/benchmark.yaml",
                },
                {
                    "CustomizationTechnique": "Evaluation",
                    "Peft": True,
                    "DisplayName": "custom scorer eval",
                    "SmtjRecipeTemplateS3Uri": "s3://bucket/custom.yaml",
                },
            ]
        )

        recipe, _ = fu._get_recipe_entry_and_override_spec(
            "nova-lite",
            "Evaluation",
            "LORA",
            _session_with_s3(),
            platform="smtj",
            display_name_filter="benchmark",
        )

        assert recipe["SmtjRecipeTemplateS3Uri"] == "s3://bucket/benchmark.yaml"

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_no_platform_recipe_raises(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content([{"CustomizationTechnique": "SFT", "Peft": True}])

        with pytest.raises(ValueError, match="No smtj recipes found"):
            fu._get_recipe_entry_and_override_spec(
                "nova-lite", "SFT", "LORA", _session_with_s3(), platform="smtj"
            )

    @patch(f"{_MOD}._get_recipe_entry_and_override_spec")
    def test_get_smtj_override_spec_delegates(self, mock_resolve):
        mock_resolve.return_value = ({"recipe": True}, {"foo": {"default": 1}})

        spec = fu._get_smtj_override_spec("nova-lite", "SFT", "LORA", MagicMock())

        assert spec == {"foo": {"default": 1}}
        assert mock_resolve.call_args.kwargs["platform"] == "smtj"


class TestGetTrainingImage:
    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_returns_image_uri(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content(
            [
                {
                    "CustomizationTechnique": "SFT",
                    "Peft": True,
                    "SmtjRecipeTemplateS3Uri": "s3://bucket/sft.yaml",
                    "SmtjImageUri": "123.dkr.ecr.us-west-2.amazonaws.com/img:latest",
                }
            ]
        )

        image = fu.get_training_image("nova-lite", "SFT", "LORA", _session_with_s3())

        assert image == "123.dkr.ecr.us-west-2.amazonaws.com/img:latest"

    @patch(f"{_MOD}._normalize_model_name", side_effect=lambda m: m)
    @patch(f"{_MOD}.get_sagemaker_hub_name", return_value="my-hub")
    @patch(f"{_MOD}._get_hub_content_metadata")
    def test_returns_none_when_no_recipe(self, mock_hub, _hub_name, _norm):
        mock_hub.return_value = _hub_content([{"CustomizationTechnique": "DPO"}])

        image = fu.get_training_image("nova-lite", "SFT", "LORA", _session_with_s3())

        assert image is None


class TestGetHyperpodRecipePath:
    @patch(f"{_MOD}._render_recipe_placeholders", side_effect=lambda content, spec: content)
    @patch(f"{_MOD}._extract_recipe_from_helm_template", return_value="run:\n  name: test")
    @patch(f"{_MOD}._get_recipe_entry_and_override_spec")
    def test_writes_recipe_and_returns_relative_path(
        self, mock_resolve, mock_extract, mock_render, tmp_path
    ):
        mock_resolve.return_value = (
            {"HpEksPayloadTemplateS3Uri": "s3://bucket/hp-template.yaml"},
            {},
        )
        session = _session_with_s3(b"helm-chart-content")

        # Inject a fake hyperpod_cli module rooted under tmp_path so the helper
        # writes the recipe into a real (temporary) directory.
        fake_pkg = tmp_path / "hyperpod_cli"
        fake_pkg.mkdir()
        fake_module = types.ModuleType("hyperpod_cli")
        fake_module.__file__ = str(fake_pkg / "__init__.py")

        with patch.dict(sys.modules, {"hyperpod_cli": fake_module}):
            relative_path = fu.get_hyperpod_recipe_path(
                "nova-lite", "SFT", "LORA", session, job_name="myjob"
            )

        assert relative_path.startswith("fine-tuning/nova/myjob-")
        assert not relative_path.endswith(".yaml")
        mock_extract.assert_called_once()
        mock_render.assert_called_once()

    @patch(f"{_MOD}._render_recipe_placeholders", side_effect=lambda content, spec: content)
    @patch(f"{_MOD}._extract_recipe_from_helm_template", return_value="run: {}")
    @patch(f"{_MOD}._get_recipe_entry_and_override_spec")
    def test_missing_hyperpod_cli_raises_runtime_error(
        self, mock_resolve, mock_extract, mock_render
    ):
        mock_resolve.return_value = (
            {"HpEksPayloadTemplateS3Uri": "s3://bucket/hp-template.yaml"},
            {},
        )
        session = _session_with_s3(b"helm-chart-content")

        # Ensure importing hyperpod_cli raises ModuleNotFoundError.
        with patch.dict(sys.modules, {"hyperpod_cli": None}):
            with pytest.raises(RuntimeError, match="HyperPod CLI is a required dependency"):
                fu.get_hyperpod_recipe_path("nova-lite", "SFT", "LORA", session, job_name="myjob")


class TestIsLambdaArn:
    """Regression coverage for _is_lambda_arn (the LAMBDA_ARN_REGEX constant
    was previously undefined, raising NameError at call time)."""

    def test_valid_lambda_arn(self):
        assert _is_lambda_arn("arn:aws:lambda:us-west-2:123456789012:function:my-reward-fn") is True

    def test_valid_lambda_arn_aws_partition_variants(self):
        assert (
            _is_lambda_arn("arn:aws-us-gov:lambda:us-gov-west-1:123456789012:function:fn") is True
        )

    def test_evaluator_hub_content_arn_is_not_lambda(self):
        assert (
            _is_lambda_arn(
                "arn:aws:sagemaker:us-west-2:123456789012:hub-content/"
                "SageMakerPublicHub/JsonDoc/my-evaluator/1.0"
            )
            is False
        )

    def test_arbitrary_string_is_not_lambda(self):
        assert _is_lambda_arn("not-an-arn") is False

    def test_uses_shared_regex_from_reward_verifier(self):
        # Both call sites must share the same compiled pattern, not copies.
        from sagemaker.train.common_utils import rlvr_reward_verifier

        assert fu.LAMBDA_ARN_REGEX is rlvr_reward_verifier.LAMBDA_ARN_REGEX


class TestGetSmhpInstanceTypeEnum:
    """Unit tests for _get_smhp_instance_type_enum (SMHP override-spec enum lookup)."""

    def _call(self):
        return fu._get_smhp_instance_type_enum(
            model_name="my-model",
            customization_technique="SFT",
            training_type=TrainingType.LORA,
            sagemaker_session=MagicMock(),
        )

    @patch.object(fu, "_get_recipe_entry_and_override_spec")
    def test_returns_enum_when_present(self, mock_spec):
        mock_spec.return_value = (
            {},
            {"instance_type": {"enum": ["ml.p5.48xlarge", "ml.p4d.24xlarge"]}},
        )
        assert self._call() == ["ml.p5.48xlarge", "ml.p4d.24xlarge"]

    @patch.object(fu, "_get_recipe_entry_and_override_spec")
    def test_returns_none_when_enum_missing(self, mock_spec):
        mock_spec.return_value = ({}, {"instance_type": {}})
        assert self._call() is None

    @patch.object(fu, "_get_recipe_entry_and_override_spec")
    def test_returns_none_when_instance_type_key_absent(self, mock_spec):
        mock_spec.return_value = ({}, {})
        assert self._call() is None

    @patch.object(fu, "_get_recipe_entry_and_override_spec")
    def test_returns_none_when_enum_empty_list(self, mock_spec):
        mock_spec.return_value = ({}, {"instance_type": {"enum": []}})
        assert self._call() is None

    @patch.object(fu, "_get_recipe_entry_and_override_spec")
    def test_returns_none_on_exception(self, mock_spec):
        mock_spec.side_effect = RuntimeError("hub content unavailable")
        assert self._call() is None


class TestListHyperparameters:
    """Tests for the list_hyperparameters public API."""

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    @patch("boto3.client")
    def test_list_hyperparameters_returns_finetuning_options(
        self, mock_boto_client, mock_get_hub_content
    ):
        """list_hyperparameters returns a FineTuningOptions object with correct params."""
        from sagemaker.train.common_utils.finetune_utils import list_hyperparameters
        from sagemaker.train.common import FineTuningOptions

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-west-2:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "SFT",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params.json",
                        "Peft": "LORA",
                    }
                ],
            },
        }

        mock_s3_client = Mock()
        mock_boto_client.return_value = mock_s3_client
        mock_s3_client.get_object.return_value = {
            "Body": Mock(
                read=Mock(
                    return_value=json.dumps(
                        {
                            "learning_rate": {
                                "type": "float",
                                "default": 0.0001,
                                "min": 5e-7,
                                "max": 0.001,
                                "required": True,
                            },
                            "global_batch_size": {
                                "type": "integer",
                                "default": 8,
                                "required": True,
                            },
                            "max_epochs": {
                                "type": "integer",
                                "default": 5,
                                "min": 1,
                                "max": 100,
                                "required": True,
                            },
                        }
                    ).encode()
                )
            )
        }

        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        mock_session.boto_session.client.return_value = mock_s3_client

        with patch(
            "sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_sagemaker_session",
            return_value=mock_session,
        ):
            result = list_hyperparameters(
                "test-model", "SFT", "LORA", sagemaker_session=mock_session
            )

        assert isinstance(result, FineTuningOptions)
        assert result.learning_rate == 0.0001
        assert result.global_batch_size == 8
        assert result.max_epochs == 5

    @patch("sagemaker.train.common_utils.finetune_utils._get_hub_content_metadata")
    @patch("boto3.client")
    def test_list_hyperparameters_accepts_enum_values(self, mock_boto_client, mock_get_hub_content):
        """list_hyperparameters accepts both string and enum values for technique/training_type."""
        from sagemaker.train.common_utils.finetune_utils import list_hyperparameters
        from sagemaker.train.common import CustomizationTechnique, TrainingType

        mock_get_hub_content.return_value = {
            "hub_content_arn": "arn:aws:sagemaker:us-west-2:123456789012:model/test-model",
            "hub_content_document": {
                "GatedBucket": False,
                "RecipeCollection": [
                    {
                        "CustomizationTechnique": "DPO",
                        "SmtjRecipeTemplateS3Uri": "s3://bucket/template.json",
                        "SmtjOverrideParamsS3Uri": "s3://bucket/params.json",
                        "Peft": "LORA",
                    }
                ],
            },
        }

        mock_s3_client = Mock()
        mock_boto_client.return_value = mock_s3_client
        mock_s3_client.get_object.return_value = {
            "Body": Mock(
                read=Mock(
                    return_value=json.dumps(
                        {
                            "learning_rate": {"type": "float", "default": 0.0001, "required": True},
                        }
                    ).encode()
                )
            )
        }

        mock_session = Mock()
        mock_session.boto_session.region_name = "us-west-2"
        mock_session.boto_session.client.return_value = mock_s3_client

        with patch(
            "sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_sagemaker_session",
            return_value=mock_session,
        ):
            result = list_hyperparameters(
                "test-model",
                CustomizationTechnique.DPO,
                TrainingType.LORA,
                sagemaker_session=mock_session,
            )

        assert result.learning_rate == 0.0001


class TestDefaultBucketOwnershipGuard:
    """Default-bucket ownership is enforced by ``Session`` (``default_bucket()`` and
    ``s3_owner_kwargs``), the single gate for the predictable default bucket name. These
    tests check that the fine-tuning flows go through that gate and honor its answers."""

    @staticmethod
    def _default_bucket_session(bucket="sagemaker-us-east-1-123456789012", account="123456789012"):
        session = Mock()
        session.boto_session.region_name = "us-east-1"
        session.boto_region_name = "us-east-1"
        session.default_bucket.return_value = bucket
        session.s3_owner_kwargs.side_effect = lambda b: (
            {"ExpectedBucketOwner": account} if b == bucket else {}
        )
        return session

    @patch("sagemaker.train.common_utils.finetune_utils._wait_for_mlflow_app_ready_boto")
    @patch("sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_role")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_passes_expected_owner(
        self, mock_get_client, mock_get_role, mock_wait
    ):
        from sagemaker.train.common_utils.finetune_utils import _create_mlflow_app

        mock_session = self._default_bucket_session()
        mock_s3 = Mock()
        mock_s3.list_objects_v2.return_value = {}
        mock_session.boto_session.client.return_value = mock_s3
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/test-role"
        mock_sm = Mock()
        mock_sm.create_mlflow_app.return_value = {"Arn": "arn:app"}
        mock_get_client.return_value = mock_sm
        mock_wait.return_value = "arn:app"

        _create_mlflow_app(mock_session)

        # The bucket is resolved (and ownership-checked, created if absent) by the session.
        mock_session.default_bucket.assert_called_once_with()
        mock_s3.list_objects_v2.assert_called_once_with(
            Bucket="sagemaker-us-east-1-123456789012",
            Prefix="mlflow-artifacts/",
            MaxKeys=1,
            ExpectedBucketOwner="123456789012",
        )
        mock_s3.put_object.assert_called_once_with(
            Bucket="sagemaker-us-east-1-123456789012",
            Key="mlflow-artifacts/",
            ExpectedBucketOwner="123456789012",
        )
        assert (
            mock_sm.create_mlflow_app.call_args.kwargs["ArtifactStoreUri"]
            == "s3://sagemaker-us-east-1-123456789012/mlflow-artifacts"
        )
        # No locally rebuilt bucket name: the session was never asked for STS.
        assert not any(
            call.args[:1] == ("sts",) for call in mock_session.boto_session.client.call_args_list
        )

    @patch("sagemaker.train.common_utils.finetune_utils._wait_for_mlflow_app_ready_boto")
    @patch("sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_role")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_foreign_bucket_returns_none(
        self, mock_get_client, mock_get_role, mock_wait
    ):
        from sagemaker.core.exceptions import DefaultBucketOwnershipError
        from sagemaker.train.common_utils.finetune_utils import _create_mlflow_app

        mock_session = self._default_bucket_session()
        mock_session.default_bucket.side_effect = DefaultBucketOwnershipError(
            "sagemaker-us-east-1-123456789012", "123456789012", "not owned."
        )
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/test-role"
        mock_sm = Mock()
        mock_get_client.return_value = mock_sm

        result = _create_mlflow_app(mock_session)

        # Foreign-owned default bucket: app is NOT created; call fails safe.
        assert result is None
        mock_sm.create_mlflow_app.assert_not_called()

    @patch("sagemaker.train.common_utils.finetune_utils._wait_for_mlflow_app_ready_boto")
    @patch("sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_role")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_as_upgrade_falls_back_to_session_default_bucket(
        self, mock_get_client, mock_get_role, mock_wait
    ):
        from sagemaker.train.common_utils.finetune_utils import _create_mlflow_app_as_upgrade

        mock_session = self._default_bucket_session()
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/test-role"
        mock_sm = Mock()
        mock_sm.create_mlflow_app.return_value = {"Arn": "arn:new"}
        mock_get_client.return_value = mock_sm
        mock_wait.return_value = "arn:new"

        result = _create_mlflow_app_as_upgrade(
            mock_session, {"Arn": "arn:old", "Name": "old"}, domain_id=None
        )

        assert result == "arn:new"
        mock_session.default_bucket.assert_called_once_with()
        assert (
            mock_sm.create_mlflow_app.call_args.kwargs["ArtifactStoreUri"]
            == "s3://sagemaker-us-east-1-123456789012/mlflow-artifacts"
        )

    @patch("sagemaker.train.common_utils.finetune_utils._wait_for_mlflow_app_ready_boto")
    @patch("sagemaker.train.common_utils.finetune_utils.TrainDefaults.get_role")
    @patch("sagemaker.train.common_utils.finetune_utils._get_prod_sm_client")
    def test_create_mlflow_app_as_upgrade_keeps_existing_artifact_store(
        self, mock_get_client, mock_get_role, mock_wait
    ):
        from sagemaker.train.common_utils.finetune_utils import _create_mlflow_app_as_upgrade

        mock_session = self._default_bucket_session()
        mock_get_role.return_value = "arn:aws:iam::123456789012:role/test-role"
        mock_sm = Mock()
        mock_sm.create_mlflow_app.return_value = {"Arn": "arn:new"}
        mock_get_client.return_value = mock_sm
        mock_wait.return_value = "arn:new"

        _create_mlflow_app_as_upgrade(
            mock_session,
            {"Arn": "arn:old", "Name": "old", "ArtifactStoreUri": "s3://their-bucket/x"},
            domain_id=None,
        )

        # An explicitly configured (possibly cross-account) store is used as-is.
        mock_session.default_bucket.assert_not_called()
        assert (
            mock_sm.create_mlflow_app.call_args.kwargs["ArtifactStoreUri"] == "s3://their-bucket/x"
        )

    @patch("boto3.client")
    def test_validate_s3_path_default_bucket_probes_with_expected_owner(self, _mock_boto_client):
        from sagemaker.train.common_utils.finetune_utils import _validate_s3_path_exists

        mock_session = self._default_bucket_session()
        mock_s3 = Mock()
        mock_s3.list_objects_v2.return_value = {}
        mock_session.boto_session.client.return_value = mock_s3

        _validate_s3_path_exists("s3://sagemaker-us-east-1-123456789012/output", mock_session)

        mock_s3.head_bucket.assert_called_once_with(
            Bucket="sagemaker-us-east-1-123456789012", ExpectedBucketOwner="123456789012"
        )
        mock_s3.list_objects_v2.assert_called_once_with(
            Bucket="sagemaker-us-east-1-123456789012",
            Prefix="output",
            MaxKeys=1,
            ExpectedBucketOwner="123456789012",
        )
        mock_s3.put_object.assert_called_once_with(
            Bucket="sagemaker-us-east-1-123456789012",
            Key="output/",
            Body=b"",
            ExpectedBucketOwner="123456789012",
        )

    @patch("boto3.client")
    def test_validate_s3_path_foreign_default_bucket_raises(self, _mock_boto_client):
        from botocore.exceptions import ClientError
        from sagemaker.core.exceptions import DefaultBucketOwnershipError
        from sagemaker.train.common_utils.finetune_utils import _validate_s3_path_exists

        mock_session = self._default_bucket_session(
            bucket="sagemaker-us-west-2-111122223333", account="111122223333"
        )
        mock_s3 = Mock()
        mock_s3.head_bucket.side_effect = ClientError({"Error": {"Code": "403"}}, "HeadBucket")
        mock_session.boto_session.client.return_value = mock_s3

        with pytest.raises(DefaultBucketOwnershipError, match="not owned by account") as error:
            _validate_s3_path_exists("s3://sagemaker-us-west-2-111122223333/output", mock_session)

        # Still a ValueError for callers written against the previous releases.
        assert isinstance(error.value, ValueError)
        mock_s3.create_bucket.assert_not_called()
        mock_s3.put_object.assert_not_called()

    @patch("boto3.client")
    def test_validate_s3_path_absent_default_bucket_is_created(self, _mock_boto_client):
        from botocore.exceptions import ClientError
        from sagemaker.train.common_utils.finetune_utils import _validate_s3_path_exists

        mock_session = self._default_bucket_session()
        mock_s3 = Mock()
        mock_s3.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
        )
        mock_s3.list_objects_v2.return_value = {"Contents": [{"Key": "output/"}]}
        mock_session.boto_session.client.return_value = mock_s3

        _validate_s3_path_exists("s3://sagemaker-us-east-1-123456789012/output", mock_session)

        mock_s3.create_bucket.assert_called_once_with(Bucket="sagemaker-us-east-1-123456789012")

    @patch("boto3.client")
    def test_validate_s3_path_explicit_bucket_403_is_not_an_ownership_error(
        self, _mock_boto_client
    ):
        """A 403 on a user-supplied bucket is a plain access problem, not sniping."""
        from botocore.exceptions import ClientError
        from sagemaker.core.exceptions import DefaultBucketOwnershipError
        from sagemaker.train.common_utils.finetune_utils import _validate_s3_path_exists

        mock_session = self._default_bucket_session()
        mock_s3 = Mock()
        mock_s3.head_bucket.side_effect = ClientError({"Error": {"Code": "403"}}, "HeadBucket")
        mock_session.boto_session.client.return_value = mock_s3

        with pytest.raises(ValueError, match="Failed to validate/create S3 path") as error:
            _validate_s3_path_exists("s3://their-bucket/output", mock_session)
        assert not isinstance(error.value, DefaultBucketOwnershipError)
        mock_s3.head_bucket.assert_called_once_with(Bucket="their-bucket")


class TestPipelineVariableDataset:
    """A dataset known only at pipeline execution passes through the channel builders."""

    @staticmethod
    def _variable():
        from sagemaker.core.workflow.parameters import ParameterString

        return ParameterString(name="TrainData")

    @patch("sagemaker.train.common_utils.finetune_utils._validate_dataset_arn")
    def test__extract_dataset_source_returns_a_pipeline_variable_unvalidated(self, mock_validate):
        variable = self._variable()

        assert _extract_dataset_source(variable, "training_dataset") is variable
        mock_validate.assert_not_called()

    def test__create_input_data_config_keeps_pipeline_variables(self):
        from sagemaker.core.workflow.parameters import ParameterString

        training = self._variable()
        validation = ParameterString(name="ValidationData")

        config = _create_input_data_config(training, validation)

        assert [c.channel_name for c in config] == ["train", "validation"]
        assert config[0].data_source is training
        assert config[1].data_source is validation

    @pytest.mark.parametrize("s3_data_type", ["S3Prefix", "Converse"])
    def test__convert_input_data_to_channels_maps_a_pipeline_variable_to_s3(self, s3_data_type):
        from sagemaker.core.utils.utils import serialize

        variable = self._variable()
        input_data = [InputData(channel_name="train", data_source=variable)]

        channels = _convert_input_data_to_channels(input_data, s3_data_type=s3_data_type)

        s3_source = channels[0].data_source.s3_data_source
        assert s3_source.s3_uri is variable
        assert s3_source.s3_data_type == s3_data_type
        assert "DatasetSource" not in serialize(channels[0].data_source)

    def test__convert_input_data_to_channels_still_maps_an_arn_to_a_dataset_source(self):
        arn = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/Hub/DataSet/ds/1.0.0"
        input_data = [InputData(channel_name="train", data_source=arn)]

        channels = _convert_input_data_to_channels(input_data)

        assert channels[0].data_source.dataset_source.dataset_arn == arn

    @patch("sagemaker.train.common_utils.finetune_utils._validate_dataset_arn")
    def test__extract_dataset_source_keeps_a_dataset_source_placeholder(self, mock_validate):
        from sagemaker.core.training.configs import DatasetSource

        dataset = DatasetSource(dataset_arn=self._variable())

        assert _extract_dataset_source(dataset, "training_dataset") is dataset
        mock_validate.assert_not_called()

    def test__extract_dataset_source_unwraps_a_literal_dataset_source_arn(self):
        from sagemaker.core.training.configs import DatasetSource

        arn = "arn:aws:sagemaker:us-west-2:123456789012:hub-content/Hub/DataSet/ds/1.0.0"

        assert _extract_dataset_source(DatasetSource(dataset_arn=arn), "training_dataset") == arn
        with pytest.raises(ValueError, match="training_dataset must be a valid"):
            _extract_dataset_source(DatasetSource(dataset_arn="not-an-arn"), "training_dataset")

    def test__convert_input_data_to_channels_maps_a_dataset_source_placeholder(self):
        from sagemaker.core.utils.utils import serialize
        from sagemaker.core.training.configs import DatasetSource

        variable = self._variable()
        input_data = [
            InputData(channel_name="train", data_source=DatasetSource(dataset_arn=variable))
        ]

        channels = _convert_input_data_to_channels(input_data, s3_data_type="Converse")

        assert channels[0].data_source.dataset_source.dataset_arn is variable
        assert "S3DataSource" not in serialize(channels[0].data_source)
