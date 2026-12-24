# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Unit tests for dataset_builder.py"""

import datetime
import json

import pytest
from botocore.exceptions import ClientError
from unittest.mock import Mock, patch, MagicMock
import pandas as pd

from sagemaker.mlops.feature_store import FeatureGroup
from sagemaker.mlops.feature_store.dataset_builder import (
    DatasetBuilder,
    FeatureGroupToBeMerged,
    TableType,
    JoinTypeEnum,
    JoinComparatorEnum,
    construct_feature_group_to_be_merged,
)
from sagemaker.mlops.feature_store.feature_definition import (
    FeatureDefinition,
    FeatureTypeEnum,
)


class TestTableType:
    def test_feature_group_value(self):
        assert TableType.FEATURE_GROUP.value == "FeatureGroup"

    def test_data_frame_value(self):
        assert TableType.DATA_FRAME.value == "DataFrame"


class TestJoinTypeEnum:
    def test_inner_join(self):
        assert JoinTypeEnum.INNER_JOIN.value == "JOIN"

    def test_left_join(self):
        assert JoinTypeEnum.LEFT_JOIN.value == "LEFT JOIN"

    def test_right_join(self):
        assert JoinTypeEnum.RIGHT_JOIN.value == "RIGHT JOIN"

    def test_full_join(self):
        assert JoinTypeEnum.FULL_JOIN.value == "FULL JOIN"

    def test_cross_join(self):
        assert JoinTypeEnum.CROSS_JOIN.value == "CROSS JOIN"


class TestJoinComparatorEnum:
    def test_equals(self):
        assert JoinComparatorEnum.EQUALS.value == "="

    def test_greater_than(self):
        assert JoinComparatorEnum.GREATER_THAN.value == ">"

    def test_less_than(self):
        assert JoinComparatorEnum.LESS_THAN.value == "<"


class TestFeatureGroupToBeMerged:
    def test_initialization(self):
        fg = FeatureGroupToBeMerged(
            features=["id", "value"],
            included_feature_names=["id", "value"],
            projected_feature_names=["id", "value"],
            catalog="AwsDataCatalog",
            database="sagemaker_featurestore",
            table_name="my_table",
            record_identifier_feature_name="id",
            event_time_identifier_feature=FeatureDefinition(
                feature_name="event_time",
                feature_type="String",
            ),
        )

        assert fg.features == ["id", "value"]
        assert fg.catalog == "AwsDataCatalog"
        assert fg.table_name == "my_table"
        assert fg.join_type == JoinTypeEnum.INNER_JOIN
        assert fg.join_comparator == JoinComparatorEnum.EQUALS

    def test_custom_join_settings(self):
        fg = FeatureGroupToBeMerged(
            features=["id"],
            included_feature_names=["id"],
            projected_feature_names=["id"],
            catalog="AwsDataCatalog",
            database="db",
            table_name="table",
            record_identifier_feature_name="id",
            event_time_identifier_feature=FeatureDefinition(
                feature_name="ts",
                feature_type="String",
            ),
            join_type=JoinTypeEnum.LEFT_JOIN,
            join_comparator=JoinComparatorEnum.GREATER_THAN,
        )

        assert fg.join_type == JoinTypeEnum.LEFT_JOIN
        assert fg.join_comparator == JoinComparatorEnum.GREATER_THAN


class TestConstructFeatureGroupToBeMerged:
    @patch("sagemaker.mlops.feature_store.dataset_builder.FeatureGroup")
    def test_constructs_from_feature_group(self, mock_fg_class):
        mock_fg = MagicMock()
        mock_fg.feature_group_name = "test-fg"
        mock_fg.record_identifier_feature_name = "id"
        mock_fg.event_time_feature_name = "event_time"
        mock_fg.feature_definitions = [
            MagicMock(feature_name="id", feature_type="Integral"),
            MagicMock(feature_name="value", feature_type="Fractional"),
            MagicMock(feature_name="event_time", feature_type="String"),
        ]
        mock_fg.offline_store_config.data_catalog_config.catalog = "MyCatalog"
        mock_fg.offline_store_config.data_catalog_config.database = "MyDatabase"
        mock_fg.offline_store_config.data_catalog_config.table_name = "MyTable"
        mock_fg.offline_store_config.data_catalog_config.disable_glue_table_creation = False
        mock_fg_class.get.return_value = mock_fg

        target_fg = MagicMock()
        target_fg.feature_group_name = "test-fg"

        result = construct_feature_group_to_be_merged(
            target_feature_group=target_fg,
            included_feature_names=["id", "value"],
        )

        assert result.table_name == "MyTable"
        assert result.database == "MyDatabase"
        assert result.record_identifier_feature_name == "id"
        assert result.table_type == TableType.FEATURE_GROUP

    @patch("sagemaker.mlops.feature_store.dataset_builder.FeatureGroup")
    def test_raises_when_no_metastore(self, mock_fg_class):
        mock_fg = MagicMock()
        mock_fg.feature_group_name = "test-fg"
        mock_fg.offline_store_config = None
        mock_fg_class.get.return_value = mock_fg

        target_fg = MagicMock()
        target_fg.feature_group_name = "test-fg"

        with pytest.raises(RuntimeError, match="No metastore"):
            construct_feature_group_to_be_merged(target_fg, None)


class TestDatasetBuilder:
    @pytest.fixture
    def mock_session(self):
        return Mock()

    @pytest.fixture
    def sample_dataframe(self):
        return pd.DataFrame(
            {
                "id": [1, 2, 3],
                "value": [1.1, 2.2, 3.3],
                "event_time": ["2024-01-01", "2024-01-02", "2024-01-03"],
            }
        )

    def test_initialization_with_dataframe(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        assert builder._output_path == "s3://bucket/output"
        assert builder._record_identifier_feature_name == "id"

    def test_fluent_api_point_in_time(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        result = builder.point_in_time_accurate_join()

        assert result is builder
        assert builder._point_in_time_accurate_join is True

    def test_fluent_api_include_duplicated(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        result = builder.include_duplicated_records()

        assert result is builder
        assert builder._include_duplicated_records is True

    def test_fluent_api_include_deleted(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        result = builder.include_deleted_records()

        assert result is builder
        assert builder._include_deleted_records is True

    def test_fluent_api_number_of_recent_records(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        result = builder.with_number_of_recent_records_by_record_identifier(5)

        assert result is builder
        assert builder._number_of_recent_records == 5

    def test_fluent_api_number_of_records(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        result = builder.with_number_of_records_from_query_results(100)

        assert result is builder
        assert builder._number_of_records == 100

    def test_fluent_api_as_of(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        timestamp = datetime.datetime(2024, 1, 15, 12, 0, 0)
        result = builder.as_of(timestamp)

        assert result is builder
        assert builder._write_time_ending_timestamp == timestamp

    def test_fluent_api_event_time_range(self, mock_session, sample_dataframe):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        start = datetime.datetime(2024, 1, 1)
        end = datetime.datetime(2024, 1, 31)
        result = builder.with_event_time_range(start, end)

        assert result is builder
        assert builder._event_time_starting_timestamp == start
        assert builder._event_time_ending_timestamp == end

    @patch.object(DatasetBuilder, "_run_query")
    @patch("sagemaker.mlops.feature_store.dataset_builder.construct_feature_group_to_be_merged")
    def test_with_feature_group(self, mock_construct, mock_run, mock_session, sample_dataframe):
        mock_fg_to_merge = MagicMock()
        mock_construct.return_value = mock_fg_to_merge

        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=sample_dataframe,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
        )

        mock_fg = MagicMock()
        result = builder.with_feature_group(mock_fg, target_feature_name_in_base="id")

        assert result is builder
        assert len(builder._feature_groups_to_be_merged) == 1


class TestDatasetBuilderCreate:
    @pytest.fixture
    def mock_session(self):
        return Mock()

    def test_create_with_feature_group(self, mock_session):
        mock_fg = MagicMock(spec=FeatureGroup)
        builder = DatasetBuilder.create(
            base=mock_fg,
            output_path="s3://bucket/output",
            session=mock_session,
        )
        assert builder._base == mock_fg
        assert builder._output_path == "s3://bucket/output"

    def test_create_with_dataframe(self, mock_session):
        df = pd.DataFrame({"id": [1], "value": [10]})
        builder = DatasetBuilder.create(
            base=df,
            output_path="s3://bucket/output",
            session=mock_session,
            record_identifier_feature_name="id",
            event_time_identifier_feature_name="event_time",
        )
        assert builder._record_identifier_feature_name == "id"

    def test_create_with_dataframe_requires_identifiers(self, mock_session):
        df = pd.DataFrame({"id": [1], "value": [10]})
        with pytest.raises(ValueError, match="record_identifier_feature_name"):
            DatasetBuilder.create(
                base=df,
                output_path="s3://bucket/output",
                session=mock_session,
            )


class TestDatasetBuilderValidation:
    @pytest.fixture
    def mock_session(self):
        session = Mock()
        session.sagemaker_config = {}
        return session

    def test_to_csv_raises_for_invalid_base(self, mock_session):
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base="invalid",  # Not DataFrame or FeatureGroup
            _output_path="s3://bucket/output",
        )

        with pytest.raises(ValueError, match="must be either"):
            builder.to_csv_file()


class TestDatasetBuilderRegisterAsDataset:
    """Tests for the register_as_dataset lineage feature."""

    @pytest.fixture
    def mock_session(self):
        return Mock()

    @pytest.fixture
    def mock_feature_group(self):
        fg = MagicMock(spec=FeatureGroup)
        fg.feature_group_name = "customers-fg"
        fg.feature_group_arn = "arn:aws:sagemaker:us-west-2:123456789012:feature-group/customers-fg"
        return fg

    def test_register_as_dataset_default_false(self, mock_session):
        """Default register_as_dataset is False."""
        builder = DatasetBuilder.create(
            base=MagicMock(spec=FeatureGroup),
            output_path="s3://bucket/output",
            session=mock_session,
        )
        assert builder._register_as_dataset is False

    def test_register_as_dataset_true_sets_flag(self, mock_session):
        """register_as_dataset=True is stored correctly."""
        builder = DatasetBuilder.create(
            base=MagicMock(spec=FeatureGroup),
            output_path="s3://bucket/output",
            session=mock_session,
            register_as_dataset=True,
        )
        assert builder._register_as_dataset is True

    def test_collect_source_fg_arns_from_base(self, mock_session, mock_feature_group):
        """Collects base FG ARN."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )
        arns = builder._collect_source_feature_group_arns()
        assert arns == ["arn:aws:sagemaker:us-west-2:123456789012:feature-group/customers-fg"]

    def test_collect_source_fg_arns_with_merged_fg(self, mock_session, mock_feature_group):
        """Collects base + merged FG ARNs."""
        merged_fg = MagicMock(spec=FeatureGroup)
        merged_fg.feature_group_arn = (
            "arn:aws:sagemaker:us-west-2:123456789012:feature-group/orders-fg"
        )

        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )
        builder._source_feature_groups.append(merged_fg)

        arns = builder._collect_source_feature_group_arns()
        assert len(arns) == 2
        assert "arn:aws:sagemaker:us-west-2:123456789012:feature-group/customers-fg" in arns
        assert "arn:aws:sagemaker:us-west-2:123456789012:feature-group/orders-fg" in arns

    def test_collect_source_fg_arns_deduplicates(self, mock_session, mock_feature_group):
        """Doesn't duplicate ARNs if same FG used twice."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )
        builder._source_feature_groups.append(mock_feature_group)

        arns = builder._collect_source_feature_group_arns()
        assert len(arns) == 1

    def test_collect_source_fg_arns_dataframe_base_empty(self, mock_session):
        """DataFrame base has no FG ARN."""
        df = pd.DataFrame({"id": [1], "event_time": ["2024-01-01"]})
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=df,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
            _register_as_dataset=True,
        )
        arns = builder._collect_source_feature_group_arns()
        assert arns == []

    def test_register_hub_content_called_on_success(self, mock_session, mock_feature_group):
        """DataSet.create is called with correct params (lineage in description, not ContentMetadata)."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )

        with patch(
            "sagemaker.ai_registry.dataset.DataSet.create",
        ) as mock_create:
            builder._register_as_hub_content_dataset(
                csv_path="s3://bucket/output/result.csv",
                query_execution_id="abc-123",
            )
            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args[1]
            assert "customers-fg" in call_kwargs["name"]
            assert call_kwargs["source"] == "s3://bucket/output/result.csv"
            assert call_kwargs.get("content_metadata") is None
            assert (
                "arn:aws:sagemaker:us-west-2:123456789012:feature-group/customers-fg"
                in call_kwargs["description"]
            )
            assert "abc-123" in call_kwargs["description"]
            assert "FeatureStoreDatasetBuilder" in call_kwargs["description"]
            assert call_kwargs["sagemaker_session"] == mock_session
            assert call_kwargs["wait"] is False

    def test_register_graceful_on_access_denied(self, mock_session, mock_feature_group, caplog):
        """AccessDeniedException logs warning, doesn't raise."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )

        with patch(
            "sagemaker.ai_registry.dataset.DataSet.create",
        ) as mock_create:
            mock_create.side_effect = Exception("AccessDenied: not authorized")
            # Should NOT raise
            builder._register_as_hub_content_dataset(
                csv_path="s3://bucket/output/result.csv",
            )

    def test_register_raises_on_generic_error(self, mock_session, mock_feature_group):
        """Non-permission registration failures propagate to the caller."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )

        with patch(
            "sagemaker.ai_registry.dataset.DataSet.create",
        ) as mock_create:
            mock_create.side_effect = Exception("Some service error")
            with pytest.raises(Exception, match="Some service error"):
                builder._register_as_hub_content_dataset(
                    csv_path="s3://bucket/output/result.csv",
                )

    def _mock_register_session(self, mock_session):
        from sagemaker.ai_registry.air_hub import AIRHub

        mock_session.get_caller_identity_arn.return_value = (
            "arn:aws:iam::123456789012:role/SageMakerRole"
        )
        mock_client = Mock()
        mock_client.import_hub_content.return_value = {"HubContentArn": "test-arn"}
        mock_session.sagemaker_client = mock_client
        AIRHub.hubName = "test-hub"
        AIRHub.hubDisplayName = "test-hub"
        return mock_client

    @patch(
        "sagemaker.ai_registry.dataset.TrainDefaults.get_role",
        return_value="arn:aws:iam::123456789012:role/SageMakerRole",
    )
    @patch("sagemaker.train.common_utils.finetune_utils._get_current_domain_id", return_value=None)
    @patch("sagemaker.ai_registry.dataset._determine_new_version", return_value="1.0.0")
    @patch("sagemaker.ai_registry.air_hub.AIRHub._ensure_hub_name_initialized")
    @patch("sagemaker.ai_registry.air_hub.AIRHub._create_airegistry_hub_if_not_exists")
    @patch("sagemaker.ai_registry.air_hub.AIRHub.download_from_s3")
    @patch("sagemaker.ai_registry.air_hub.AIRHub.describe_hub_content")
    @patch("sagemaker.ai_registry.dataset.DataSet.wait")
    def test_import_hub_content_omits_content_metadata(
        self,
        _mock_wait,
        mock_describe,
        _mock_download,
        _mock_create_hub,
        _mock_ensure_hub,
        _mock_version,
        _mock_domain,
        _mock_get_role,
        mock_session,
        mock_feature_group,
    ):
        """ImportHubContent document must not include ContentMetadata (rejected by the API)."""
        mock_client = self._mock_register_session(mock_session)
        mock_describe.return_value = {
            "HubContentArn": "test-arn",
            "HubContentVersion": "1.0.0",
            "CreationTime": "2024-01-01",
            "LastModifiedTime": "2024-01-01",
        }

        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )
        builder._register_as_hub_content_dataset(
            csv_path="s3://bucket/output/result.csv",
            query_execution_id="abc-123",
        )

        mock_client.import_hub_content.assert_called_once()
        document = json.loads(mock_client.import_hub_content.call_args[1]["HubContentDocument"])
        assert "ContentMetadata" not in document
        assert document["DatasetFileFormat"] == "Custom"
        assert document["DatasetType"] == "BYOD"

    @patch(
        "sagemaker.ai_registry.dataset.TrainDefaults.get_role",
        return_value="arn:aws:iam::123456789012:role/SageMakerRole",
    )
    @patch("sagemaker.train.common_utils.finetune_utils._get_current_domain_id", return_value=None)
    @patch("sagemaker.ai_registry.dataset._determine_new_version", return_value="1.0.0")
    @patch("sagemaker.ai_registry.air_hub.AIRHub._ensure_hub_name_initialized")
    @patch("sagemaker.ai_registry.air_hub.AIRHub._create_airegistry_hub_if_not_exists")
    @patch("sagemaker.ai_registry.air_hub.AIRHub.download_from_s3")
    @patch("sagemaker.ai_registry.dataset.DataSet.wait")
    def test_import_hub_content_validation_error_not_swallowed(
        self,
        _mock_wait,
        _mock_download,
        _mock_create_hub,
        _mock_ensure_hub,
        _mock_version,
        _mock_domain,
        _mock_get_role,
        mock_session,
        mock_feature_group,
    ):
        """Validation failures from ImportHubContent must not be silently swallowed."""
        mock_client = self._mock_register_session(mock_session)
        mock_client.import_hub_content.side_effect = ClientError(
            {
                "Error": {
                    "Code": "ValidationException",
                    "Message": "Invalid JSON format in dataset document",
                }
            },
            "ImportHubContent",
        )

        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )
        with pytest.raises(ClientError):
            builder._register_as_hub_content_dataset(
                csv_path="s3://bucket/output/result.csv",
            )

    def test_register_skipped_when_no_fg_arns(self, mock_session):
        """Skips registration when no FG ARNs available (DataFrame base, no merged FGs)."""
        df = pd.DataFrame({"id": [1], "event_time": ["2024-01-01"]})
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=df,
            _output_path="s3://bucket/output",
            _record_identifier_feature_name="id",
            _event_time_identifier_feature_name="event_time",
            _register_as_dataset=True,
        )

        with patch(
            "sagemaker.ai_registry.dataset.DataSet.create",
        ) as mock_create:
            builder._register_as_hub_content_dataset(
                csv_path="s3://bucket/output/result.csv",
            )
            # Should NOT call DataSet.create since no FG ARNs
            mock_create.assert_not_called()

    def test_to_csv_from_feature_group_invokes_register_when_enabled(
        self, mock_session, mock_feature_group
    ):
        """_to_csv_from_feature_group calls _register_as_hub_content_dataset when the
        register_as_dataset flag is set. This guards the wiring: the helper existed but
        was previously never invoked from the CSV extraction path."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=True,
        )

        base_fg = MagicMock()
        base_fg.event_time_identifier_feature.feature_type = FeatureTypeEnum.STRING
        athena_result = {
            "QueryExecution": {
                "QueryExecutionId": "abc-123",
                "ResultConfiguration": {"OutputLocation": "s3://bucket/output/result.csv"},
                "Query": "SELECT *",
            }
        }

        with patch(
            "sagemaker.mlops.feature_store.dataset_builder.construct_feature_group_to_be_merged",
            return_value=base_fg,
        ), patch.object(
            DatasetBuilder, "_construct_query_string", return_value="SELECT *"
        ), patch.object(
            DatasetBuilder, "_run_query", return_value=athena_result
        ), patch.object(
            DatasetBuilder, "_register_as_hub_content_dataset"
        ) as mock_register:
            csv_path, _ = builder._to_csv_from_feature_group()

        assert csv_path == "s3://bucket/output/result.csv"
        mock_register.assert_called_once_with("s3://bucket/output/result.csv", "abc-123")

    def test_to_csv_from_feature_group_skips_register_when_disabled(
        self, mock_session, mock_feature_group
    ):
        """_to_csv_from_feature_group does NOT register a Dataset when the flag is unset
        (default behavior — no extra CreateHubContent call, no extra permissions)."""
        builder = DatasetBuilder(
            _sagemaker_session=mock_session,
            _base=mock_feature_group,
            _output_path="s3://bucket/output",
            _register_as_dataset=False,
        )

        base_fg = MagicMock()
        base_fg.event_time_identifier_feature.feature_type = FeatureTypeEnum.STRING
        athena_result = {
            "QueryExecution": {
                "QueryExecutionId": "abc-123",
                "ResultConfiguration": {"OutputLocation": "s3://bucket/output/result.csv"},
                "Query": "SELECT *",
            }
        }

        with patch(
            "sagemaker.mlops.feature_store.dataset_builder.construct_feature_group_to_be_merged",
            return_value=base_fg,
        ), patch.object(
            DatasetBuilder, "_construct_query_string", return_value="SELECT *"
        ), patch.object(
            DatasetBuilder, "_run_query", return_value=athena_result
        ), patch.object(
            DatasetBuilder, "_register_as_hub_content_dataset"
        ) as mock_register:
            builder._to_csv_from_feature_group()

        mock_register.assert_not_called()
