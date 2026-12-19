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
"""Tests for ModelBuilder.register() argument handling."""

from __future__ import absolute_import

from unittest.mock import MagicMock, patch

import pytest

from sagemaker.core.model_metrics import MetricsSource as CompatMetricsSource
from sagemaker.core.model_metrics import ModelMetrics as CompatModelMetrics
from sagemaker.core.shapes import MetricsSource, ModelMetrics, ModelQuality
from sagemaker.core.shapes.shapes import BaseModel
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.properties import Properties
from sagemaker.serve.model_builder import ModelBuilder

IMAGE_URI = "123456789012.dkr.ecr.us-west-2.amazonaws.com/img:latest"
MODEL_DATA_URL = "s3://bucket/model.tar.gz"
METRICS_S3_URI = "s3://bucket/evaluation.json"

EXPECTED_MODEL_METRICS = {
    "ModelQuality": {
        "Statistics": {
            "ContentType": "application/json",
            "S3Uri": METRICS_S3_URI,
        }
    }
}


@pytest.fixture(autouse=True)
def _ambient_execution_role():
    """Stand in a resolved serving role.

    ModelBuilder resolves a default serving role at construction when none is
    supplied; these tests build with a mock session and no role.
    """
    with patch(
        "sagemaker.serve.model_builder.resolve_and_validate_role",
        return_value="arn:aws:iam::123456789012:role/ambient-execution-role",
    ):
        yield


@pytest.fixture
def builder():
    """A ModelBuilder wired to a mock session, ready to register()."""
    session = MagicMock()
    # register() is telemetry-wrapped and reads sagemaker_config.
    session.sagemaker_config = {}
    session.boto_region_name = "us-west-2"
    mb = ModelBuilder(
        image_uri=IMAGE_URI,
        s3_model_data_url=MODEL_DATA_URL,
        sagemaker_session=session,
        instance_type="ml.m5.large",
    )
    mb.framework = None
    mb.framework_version = None
    return mb


def _register(mb, **kwargs):
    """Run register() offline and return the args passed to the registry helper."""
    with patch(
        "sagemaker.serve.model_builder.create_model_package_from_containers",
        return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
    ), patch(
        "sagemaker.serve.model_builder.update_container_with_inference_params",
        side_effect=lambda **kw: kw.get("container_def"),
    ), patch.object(
        mb, "_prepare_container_def", return_value={"Image": IMAGE_URI}
    ), patch(
        "sagemaker.serve.model_builder.get_model_package_args", return_value={}
    ) as mock_args:
        mb.register(model_package_group_name="test-group", **kwargs)
    return mock_args.call_args


class TestRegisterContentAndResponseTypes:
    """content_types / response_types are optional and must not raise.

    They are declared with None defaults, so omitting them must leave them out
    of the request rather than raising AttributeError.
    """

    def test_register_without_content_and_response_types(self, builder):
        """Omitting both must succeed and pass None through."""
        call_args = _register(builder)

        assert call_args.args[0] is None
        assert call_args.args[1] is None

    def test_register_without_content_and_response_types_leaves_builder_clean(self, builder):
        """Omitting both must not invent attributes on the builder."""
        _register(builder)

        assert not hasattr(builder, "content_types")
        assert not hasattr(builder, "response_types")

    def test_register_with_content_and_response_types(self, builder):
        """Supplying both must forward them to the registry helper."""
        call_args = _register(
            builder,
            content_types=["application/json"],
            response_types=["text/csv"],
        )

        assert call_args.args[0] == ["application/json"]
        assert call_args.args[1] == ["text/csv"]

    def test_register_reuses_types_from_earlier_registration(self, builder):
        """A later call that omits the types must reuse the earlier values."""
        _register(
            builder,
            content_types=["application/json"],
            response_types=["text/csv"],
        )

        call_args = _register(builder)

        assert call_args.args[0] == ["application/json"]
        assert call_args.args[1] == ["text/csv"]


class TestRegisterModelMetrics:
    """register() must accept the ModelMetrics type its signature declares."""

    def test_register_with_core_shape_model_metrics(self, builder):
        """sagemaker.core.shapes.ModelMetrics is the declared type and must work."""
        model_metrics = ModelMetrics(
            model_quality=ModelQuality(
                statistics=MetricsSource(
                    content_type="application/json",
                    s3_uri=METRICS_S3_URI,
                )
            )
        )

        call_args = _register(builder, model_metrics=model_metrics)

        assert call_args.kwargs["model_metrics"] is model_metrics

    def test_register_with_compatibility_model_metrics(self, builder):
        """The older compatibility class must keep working."""
        model_metrics = CompatModelMetrics(
            model_statistics=CompatMetricsSource(
                content_type="application/json",
                s3_uri=METRICS_S3_URI,
            )
        )

        call_args = _register(builder, model_metrics=model_metrics)

        assert call_args.kwargs["model_metrics"] is model_metrics


class TestRegisterModelMetricsRequestShape:
    """The serialized request must carry the CreateModelPackage ModelMetrics shape."""

    def _capture_request(self, mb, **kwargs):
        """Run register() without stubbing the registry helper and return the request."""
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create, patch(
            "sagemaker.serve.model_builder.update_container_with_inference_params",
            side_effect=lambda **kw: kw.get("container_def"),
        ), patch.object(
            mb, "_prepare_container_def", return_value={"Image": IMAGE_URI}
        ):
            mb.register(model_package_group_name="test-group", **kwargs)
        return mock_create.call_args.kwargs

    def test_core_shape_model_metrics_serializes_to_request_shape(self, builder):
        """The declared core shape must produce the documented ModelMetrics structure."""
        model_metrics = ModelMetrics(
            model_quality=ModelQuality(
                statistics=MetricsSource(
                    content_type="application/json",
                    s3_uri=METRICS_S3_URI,
                )
            )
        )

        request = self._capture_request(builder, model_metrics=model_metrics)

        assert request["model_metrics"] == EXPECTED_MODEL_METRICS

    def test_compatibility_model_metrics_serializes_to_request_shape(self, builder):
        """The compatibility class must keep producing the same ModelQuality block."""
        model_metrics = CompatModelMetrics(
            model_statistics=CompatMetricsSource(
                content_type="application/json",
                s3_uri=METRICS_S3_URI,
            )
        )

        request = self._capture_request(builder, model_metrics=model_metrics)

        assert request["model_metrics"]["ModelQuality"] == EXPECTED_MODEL_METRICS["ModelQuality"]

    def test_omitted_types_are_absent_from_request(self, builder):
        """Omitted content/response types must not appear in the request at all."""
        request = self._capture_request(builder)

        assert "content_types" not in request
        assert "response_types" not in request


class TestRegisterBaseModel:
    """register(base_model=...) writes a container for uncompressed fine-tuned weights."""

    MODEL_FOLDER = "s3://bucket/job/output/model"
    BASE_MODEL = BaseModel(
        hub_content_name="meta-textgeneration-llama-3-2-1b-instruct",
        hub_content_version="1.0.0",
        recipe_name="llm-ft-recipe",
    )

    def _containers(self, mb, **kwargs):
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create:
            with patch.object(mb, "_prepare_container_def") as mock_prepare:
                mb.register(model_package_group_name="test-group", **kwargs)
        return mock_create.call_args.kwargs["containers"], mock_prepare

    def test_base_model_container_matches_uncompressed_package_shape(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers == [
            {
                "ModelDataSource": {
                    "S3DataSource": {
                        "S3Uri": self.MODEL_FOLDER + "/",
                        "S3DataType": "S3Prefix",
                        "CompressionType": "None",
                    }
                },
                "BaseModel": {
                    "HubContentName": "meta-textgeneration-llama-3-2-1b-instruct",
                    "HubContentVersion": "1.0.0",
                    "RecipeName": "llm-ft-recipe",
                },
                "IsCheckpoint": False,
            }
        ]

    def test_base_model_skips_serving_container_preparation(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        _, mock_prepare = self._containers(builder, base_model=self.BASE_MODEL)

        mock_prepare.assert_not_called()

    def test_base_model_keeps_trailing_slash(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER + "/"

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers[0]["ModelDataSource"]["S3DataSource"]["S3Uri"] == self.MODEL_FOLDER + "/"

    def test_base_model_passes_another_step_property_through(self, builder):
        folder = Properties(
            step_name="Prepare", path="ProcessingOutputConfig.Outputs[0].S3Output.S3Uri"
        )
        builder.s3_model_data_url = folder

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers[0]["ModelDataSource"]["S3DataSource"]["S3Uri"] is folder

    def test_base_model_passes_a_pipeline_parameter_through(self, builder):
        folder = ParameterString(name="ModelFolder", default_value=self.MODEL_FOLDER + "/")
        builder.s3_model_data_url = folder

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers[0]["ModelDataSource"]["S3DataSource"]["S3Uri"] is folder

    def test_base_model_without_recipe_name(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        containers, _ = self._containers(
            builder,
            base_model=BaseModel(hub_content_name="my-model", hub_content_version="2.0.0"),
        )

        assert containers[0]["BaseModel"] == {
            "HubContentName": "my-model",
            "HubContentVersion": "2.0.0",
        }

    def test_base_model_passes_model_data_source_dict_through(self, builder):
        source = {
            "S3DataSource": {
                "S3Uri": "s3://bucket/escrow/",
                "S3DataType": "S3Prefix",
                "CompressionType": "None",
            }
        }
        builder.s3_model_data_url = source

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers[0]["ModelDataSource"] == source

    def test_base_model_without_weights_writes_base_model_only(self, builder):
        builder.s3_model_data_url = None

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert containers == [
            {
                "BaseModel": {
                    "HubContentName": "meta-textgeneration-llama-3-2-1b-instruct",
                    "HubContentVersion": "1.0.0",
                    "RecipeName": "llm-ft-recipe",
                },
                "IsCheckpoint": False,
            }
        ]

    def test_base_model_prefers_s3_upload_path(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER
        builder.s3_upload_path = "s3://bucket/uploaded/model"

        containers, _ = self._containers(builder, base_model=self.BASE_MODEL)

        assert (
            containers[0]["ModelDataSource"]["S3DataSource"]["S3Uri"]
            == "s3://bucket/uploaded/model/"
        )

    def _create_kwargs(self, mb, **kwargs):
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create, patch(
            "sagemaker.serve.model_builder.update_container_with_inference_params",
            side_effect=lambda **kw: kw.get("container_def"),
        ), patch.object(
            mb, "_prepare_container_def", return_value={"Image": IMAGE_URI}
        ):
            mb.register(model_package_group_name="test-group", **kwargs)
        return mock_create.call_args.kwargs

    def test_base_model_registers_as_logged(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        request = self._create_kwargs(builder, base_model=self.BASE_MODEL)

        assert request["model_package_registration_type"] == "Logged"

    def test_base_model_keeps_caller_registration_type(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        request = self._create_kwargs(
            builder, base_model=self.BASE_MODEL, model_package_registration_type="Registered"
        )

        assert request["model_package_registration_type"] == "Registered"

    def test_without_base_model_registration_type_is_absent(self, builder):
        request = self._create_kwargs(builder)

        assert "model_package_registration_type" not in request

    def test_without_base_model_forwards_caller_registration_type(self, builder):
        request = self._create_kwargs(builder, model_package_registration_type="Logged")

        assert request["model_package_registration_type"] == "Logged"

    def _training_step_artifacts(self):
        """A step whose properties are a training job's, as TrainingStep builds them."""
        step = MagicMock()
        step.properties = Properties(
            step_name="Train", step=step, shape_name="DescribeTrainingJobResponse"
        )
        return step, step.properties.ModelArtifacts.S3ModelArtifacts

    def test_base_model_links_training_job_from_step_property(self, builder):
        step, builder.s3_model_data_url = self._training_step_artifacts()

        request = self._create_kwargs(builder, base_model=self.BASE_MODEL)

        assert request["customer_metadata_properties"] == {
            "trainingJobArn": step.properties.TrainingJobArn
        }

    def test_base_model_keeps_caller_training_job_arn(self, builder):
        _, builder.s3_model_data_url = self._training_step_artifacts()
        caller_arn = "arn:aws:sagemaker:us-west-2:1:training-job/mine"

        request = self._create_kwargs(
            builder,
            base_model=self.BASE_MODEL,
            customer_metadata_properties={"trainingJobArn": caller_arn},
        )

        assert request["customer_metadata_properties"] == {"trainingJobArn": caller_arn}

    def test_base_model_adds_training_job_arn_to_caller_properties(self, builder):
        step, builder.s3_model_data_url = self._training_step_artifacts()

        request = self._create_kwargs(
            builder,
            base_model=self.BASE_MODEL,
            customer_metadata_properties={"team": "ml"},
        )

        assert request["customer_metadata_properties"] == {
            "team": "ml",
            "trainingJobArn": step.properties.TrainingJobArn,
        }

    def test_base_model_with_plain_folder_adds_no_metadata(self, builder):
        builder.s3_model_data_url = self.MODEL_FOLDER

        request = self._create_kwargs(builder, base_model=self.BASE_MODEL)

        assert "customer_metadata_properties" not in request

    def test_base_model_without_package_or_group_name_is_refused(self, builder):
        builder.image_uri = None
        builder.s3_model_data_url = self.MODEL_FOLDER

        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers"
        ) as mock_create:
            with pytest.raises(ValueError, match="model_package_group_name or model_package_name"):
                builder.register(base_model=self.BASE_MODEL)
        mock_create.assert_not_called()

    @pytest.mark.parametrize(
        "argument", [{"nearest_model_name": "xgboost"}, {"data_input_configuration": "{}"}]
    )
    def test_base_model_refuses_inference_recommender_arguments(self, builder, argument):
        builder.s3_model_data_url = self.MODEL_FOLDER

        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers"
        ) as mock_create:
            with pytest.raises(ValueError, match=next(iter(argument))):
                builder.register(
                    model_package_group_name="test-group", base_model=self.BASE_MODEL, **argument
                )
        mock_create.assert_not_called()

    @patch(
        "sagemaker.serve.model_builder.update_container_with_inference_params",
        side_effect=lambda **kw: kw.get("container_def"),
    )
    def test_without_base_model_container_is_unchanged(self, _update, builder):
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create:
            with patch.object(
                builder,
                "_prepare_container_def",
                return_value={"Image": IMAGE_URI, "ModelDataUrl": MODEL_DATA_URL},
            ):
                builder.register(model_package_group_name="test-group")

        assert mock_create.call_args.kwargs["containers"] == [
            {"Image": IMAGE_URI, "ModelDataUrl": MODEL_DATA_URL}
        ]


class TestRegisterServerfulTrainerOutput:
    """register(base_model=...) on a builder wrapping a serverful trainer keeps what the
    trainer knows: its model package group and its technique."""

    MODEL_FOLDER = "s3://bucket/job/output/model"
    BASE_MODEL = BaseModel(
        hub_content_name="deepseek-llm-r1-distill-qwen-1-5b", hub_content_version="1.0.0"
    )

    @staticmethod
    def _trainer(group="proj-sft", technique="SFT"):
        from sagemaker.train.base_trainer import BaseTrainer

        trainer = MagicMock(spec=BaseTrainer)
        trainer.model_package_group = group
        trainer._customization_technique = technique
        return trainer

    def _register(self, builder, trainer, **kwargs):
        builder.model = trainer
        builder.s3_model_data_url = self.MODEL_FOLDER
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create:
            builder.register(base_model=self.BASE_MODEL, **kwargs)
        return mock_create.call_args.kwargs

    def test_sdk8_group_technique_and_base_model_are_kept(self, builder):
        request = self._register(builder, self._trainer())

        assert request["model_package_group_name"] == "proj-sft"
        assert request["customer_metadata_properties"] == {"technique": "SFT"}
        assert request["containers"][0]["BaseModel"] == {
            "HubContentName": "deepseek-llm-r1-distill-qwen-1-5b",
            "HubContentVersion": "1.0.0",
        }
        assert request["model_package_registration_type"] == "Logged"

    def test_sdk8_a_trainer_group_object_is_read_by_name(self, builder):
        group = MagicMock()
        group.model_package_group_name = "proj-dpo"

        request = self._register(builder, self._trainer(group=group, technique="DPO"))

        assert request["model_package_group_name"] == "proj-dpo"
        assert request["customer_metadata_properties"] == {"technique": "DPO"}

    def test_sdk8_an_explicit_group_and_metadata_win_over_the_trainer(self, builder):
        request = self._register(
            builder,
            self._trainer(),
            model_package_group_name="other-group",
            customer_metadata_properties={"technique": "custom", "owner": "me"},
        )

        assert request["model_package_group_name"] == "other-group"
        assert request["customer_metadata_properties"] == {"technique": "custom", "owner": "me"}

    def test_sdk8_a_trainer_without_a_group_still_needs_one(self, builder):
        builder.model = self._trainer(group=None)
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers"
        ) as mock_create:
            with pytest.raises(ValueError, match="model_package_group_name or model_package_name"):
                builder.register(base_model=self.BASE_MODEL)
        mock_create.assert_not_called()

    def test_sdk10_registration_without_base_model_ignores_the_trainer(self, builder):
        builder.model = self._trainer()
        with patch(
            "sagemaker.serve.model_builder.create_model_package_from_containers",
            return_value={"ModelPackageArn": "arn:aws:sagemaker:us-west-2:1:model-package/g/1"},
        ) as mock_create:
            with patch.object(
                builder, "_prepare_container_def", return_value={"Image": IMAGE_URI}
            ), patch(
                "sagemaker.serve.model_builder.update_container_with_inference_params",
                side_effect=lambda **kw: kw.get("container_def"),
            ):
                builder.register(model_package_group_name="test-group")

        request = mock_create.call_args.kwargs
        assert request["model_package_group_name"] == "test-group"
        assert not request.get("customer_metadata_properties")
