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
from unittest.mock import Mock, patch
from botocore.exceptions import ClientError

from sagemaker.core.exceptions import DefaultBucketOwnershipError
from sagemaker.core.helper.session_helper import Session


class TestSessionBucketOperations:
    """Test cases for Session bucket operations"""

    @pytest.fixture
    def mock_boto_session(self):
        """Mock boto3 session"""
        mock_session = Mock()
        mock_session.region_name = "us-west-2"
        mock_session.client.return_value = Mock()
        mock_session.resource.return_value = Mock()
        return mock_session

    def test_create_s3_bucket_if_it_does_not_exist_bucket_exists(self, mock_boto_session):
        """Test _create_s3_bucket_if_it_does_not_exist when bucket exists"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.creation_date = "2023-01-01"  # Bucket exists
        mock_s3_resource.Bucket.return_value = mock_bucket
        mock_boto_session.resource.return_value = mock_s3_resource

        session = Session(boto_session=mock_boto_session)
        session._create_s3_bucket_if_it_does_not_exist("test-bucket", "us-west-2")

        # Should not attempt to create bucket
        mock_s3_resource.create_bucket.assert_not_called()

    def test_create_s3_bucket_if_it_does_not_exist_bucket_not_exists(self, mock_boto_session):
        """Test _create_s3_bucket_if_it_does_not_exist when bucket doesn't exist"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.creation_date = None  # Bucket doesn't exist
        mock_s3_resource.Bucket.return_value = mock_bucket
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
        )
        mock_boto_session.resource.return_value = mock_s3_resource

        session = Session(boto_session=mock_boto_session)
        session._create_s3_bucket_if_it_does_not_exist("test-bucket", "us-west-2")

        # Should attempt to create bucket
        mock_s3_resource.create_bucket.assert_called_once()

    def test_create_s3_bucket_if_it_does_not_exist_us_east_1(self, mock_boto_session):
        """Test bucket creation in us-east-1 region"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.creation_date = None
        mock_s3_resource.Bucket.return_value = mock_bucket
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
        )
        mock_boto_session.resource.return_value = mock_s3_resource

        session = Session(boto_session=mock_boto_session)
        session._create_s3_bucket_if_it_does_not_exist("test-bucket", "us-east-1")

        # Should create bucket without LocationConstraint for us-east-1
        mock_s3_resource.create_bucket.assert_called_with(Bucket="test-bucket")

    def test_create_s3_bucket_if_it_does_not_exist_other_region(self, mock_boto_session):
        """Test bucket creation in non-us-east-1 region"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.creation_date = None
        mock_s3_resource.Bucket.return_value = mock_bucket
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
        )
        mock_boto_session.resource.return_value = mock_s3_resource

        session = Session(boto_session=mock_boto_session)
        session._create_s3_bucket_if_it_does_not_exist("test-bucket", "eu-west-1")

        # Should create bucket with LocationConstraint for non-us-east-1
        mock_s3_resource.create_bucket.assert_called_with(
            Bucket="test-bucket", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"}
        )

    def test_expected_bucket_owner_id_bucket_check_success(self, mock_boto_session):
        """Test expected_bucket_owner_id_bucket_check with correct owner"""
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.head_bucket.return_value = None  # Success

        session = Session(boto_session=mock_boto_session)
        # Should not raise exception
        session.expected_bucket_owner_id_bucket_check(
            "test-bucket", mock_s3_resource, "123456789012"
        )

    def test_expected_bucket_owner_id_bucket_check_forbidden(self, mock_boto_session):
        """Test expected_bucket_owner_id_bucket_check with wrong owner"""
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadBucket"
        )

        session = Session(boto_session=mock_boto_session)

        with pytest.raises(ClientError):
            session.expected_bucket_owner_id_bucket_check(
                "test-bucket", mock_s3_resource, "123456789012"
            )

    def test_general_bucket_check_if_user_has_permission_success(self, mock_boto_session):
        """Test general_bucket_check_if_user_has_permission with valid permissions"""
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.head_bucket.return_value = None  # Success

        session = Session(boto_session=mock_boto_session)
        # Should not raise exception
        session.general_bucket_check_if_user_has_permission(
            "test-bucket", mock_s3_resource, Mock(), "us-west-2", False
        )

    def test_general_bucket_check_if_user_has_permission_forbidden(self, mock_boto_session):
        """Test general_bucket_check_if_user_has_permission with forbidden access"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.name = "test-bucket"
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadBucket"
        )

        session = Session(boto_session=mock_boto_session)

        with pytest.raises(ClientError):
            session.general_bucket_check_if_user_has_permission(
                "test-bucket", mock_s3_resource, mock_bucket, "us-west-2", True
            )

    def test_create_bucket_for_not_exist_error_operation_aborted(self, mock_boto_session):
        """Test create_bucket_for_not_exist_error with OperationAborted error"""
        mock_s3_resource = Mock()
        mock_s3_resource.create_bucket.side_effect = ClientError(
            {"Error": {"Code": "OperationAborted", "Message": "conflicting conditional operation"}},
            "CreateBucket",
        )

        session = Session(boto_session=mock_boto_session)
        # Should not raise exception for OperationAborted with conflicting operation
        session.create_bucket_for_not_exist_error("test-bucket", "us-west-2", mock_s3_resource)

    def test_create_bucket_for_not_exist_error_other_error(self, mock_boto_session):
        """Test create_bucket_for_not_exist_error with other errors"""
        mock_s3_resource = Mock()
        mock_s3_resource.create_bucket.side_effect = ClientError(
            {"Error": {"Code": "InvalidBucketName", "Message": "Invalid bucket name"}},
            "CreateBucket",
        )

        session = Session(boto_session=mock_boto_session)

        with pytest.raises(ClientError):
            session.create_bucket_for_not_exist_error("test-bucket", "us-west-2", mock_s3_resource)

    def test_generate_default_sagemaker_bucket_name(self, mock_boto_session):
        """Test generate_default_sagemaker_bucket_name"""
        mock_sts_client = Mock()
        mock_sts_client.get_caller_identity.return_value = {"Account": "123456789012"}
        mock_boto_session.client.return_value = mock_sts_client
        mock_boto_session.region_name = "us-west-2"

        with patch(
            "sagemaker.core.helper.session_helper.sts_regional_endpoint",
            return_value="https://sts.us-west-2.amazonaws.com",
        ):
            session = Session(boto_session=mock_boto_session)
            bucket_name = session.generate_default_sagemaker_bucket_name(mock_boto_session)

        assert bucket_name == "sagemaker-us-west-2-123456789012"

    def test_default_bucket_with_override(self, mock_boto_session):
        """Test default_bucket with name override"""
        session = Session(boto_session=mock_boto_session, default_bucket="custom-bucket")
        session._default_bucket = "custom-bucket"

        result = session.default_bucket()
        assert result == "custom-bucket"

    def test_default_bucket_sdk_generated_with_owner_check(self, mock_boto_session):
        """Test default_bucket with SDK-generated name and owner check"""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.creation_date = "2023-01-01"  # Bucket exists
        mock_s3_resource.Bucket.return_value = mock_bucket
        mock_s3_resource.meta.client.head_bucket.return_value = None  # Success
        mock_boto_session.resource.return_value = mock_s3_resource

        mock_sts_client = Mock()
        mock_sts_client.get_caller_identity.return_value = {"Account": "123456789012"}
        mock_boto_session.client.return_value = mock_sts_client

        with patch(
            "sagemaker.core.helper.session_helper.sts_regional_endpoint",
            return_value="https://sts.us-west-2.amazonaws.com",
        ):
            session = Session(boto_session=mock_boto_session)
            session._default_bucket_set_by_sdk = True
            result = session.default_bucket()

        assert result == "sagemaker-us-west-2-123456789012"
        # Should check bucket ownership
        mock_s3_resource.meta.client.head_bucket.assert_called()


class TestGeneralBucketCheckExpectedBucketOwner:
    """Test general_bucket_check_if_user_has_permission passes ExpectedBucketOwner
    when the SDK generated the default bucket name (bucket-squatting defense).
    """

    @pytest.fixture
    def mock_boto_session(self):
        mock_session = Mock()
        mock_session.region_name = "us-west-2"
        mock_session.client.return_value = Mock()
        mock_session.resource.return_value = Mock()
        return mock_session

    def test_probe_includes_expected_owner_when_sdk_selected_name(self, mock_boto_session):
        """head_bucket should carry ExpectedBucketOwner when SDK picked the name."""
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.head_bucket.return_value = None  # 200 OK

        session = Session(boto_session=mock_boto_session)
        session._default_bucket_set_by_sdk = True
        with patch.object(session, "account_id", return_value="123456789012"):
            session.general_bucket_check_if_user_has_permission(
                "sagemaker-us-west-2-123456789012",
                mock_s3_resource,
                Mock(),
                "us-west-2",
                False,
            )

        mock_s3_resource.meta.client.head_bucket.assert_called_once_with(
            Bucket="sagemaker-us-west-2-123456789012",
            ExpectedBucketOwner="123456789012",
        )

    def test_probe_omits_expected_owner_when_user_selected_name(self, mock_boto_session):
        """Probe must NOT pass ExpectedBucketOwner when the user picked the bucket name.

        This keeps legitimate cross-account bucket overrides working.
        """
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.head_bucket.return_value = None  # 200 OK

        session = Session(boto_session=mock_boto_session)
        session._default_bucket_set_by_sdk = False
        session.general_bucket_check_if_user_has_permission(
            "customer-cross-account-bucket", mock_s3_resource, Mock(), "us-west-2", False
        )

        mock_s3_resource.meta.client.head_bucket.assert_called_once_with(
            Bucket="customer-cross-account-bucket"
        )

    def test_list_objects_probe_includes_expected_owner_when_sdk_selected(self, mock_boto_session):
        """list_objects_v2 branch (default_bucket_prefix set) passes ExpectedBucketOwner
        only when SDK picked the name.
        """
        mock_s3_resource = Mock()
        mock_s3_resource.meta.client.list_objects_v2.return_value = {}  # 200 OK

        session = Session(boto_session=mock_boto_session)
        session.default_bucket_prefix = "team-prefix"
        session._default_bucket_set_by_sdk = True
        with patch.object(session, "account_id", return_value="123456789012"):
            session.general_bucket_check_if_user_has_permission(
                "sagemaker-us-west-2-123456789012",
                mock_s3_resource,
                Mock(),
                "us-west-2",
                False,
            )

        mock_s3_resource.meta.client.list_objects_v2.assert_called_once_with(
            Bucket="sagemaker-us-west-2-123456789012",
            Prefix="team-prefix",
            ExpectedBucketOwner="123456789012",
        )

    def test_squatted_bucket_raises_on_403(self, mock_boto_session):
        """If S3 returns 403 Forbidden (bucket owned by another account),
        the probe must re-raise instead of silently accepting the bucket.
        """
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.name = "sagemaker-us-west-2-123456789012"
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "403", "Message": "Forbidden"}}, "HeadBucket"
        )

        session = Session(boto_session=mock_boto_session)
        session._default_bucket_set_by_sdk = True
        with patch.object(session, "account_id", return_value="123456789012"):
            with pytest.raises(ClientError):
                session.general_bucket_check_if_user_has_permission(
                    "sagemaker-us-west-2-123456789012",
                    mock_s3_resource,
                    mock_bucket,
                    "us-west-2",
                    True,  # bucket_creation_date_none -> enters 403 handling branch
                )

    def test_missing_bucket_still_triggers_creation(self, mock_boto_session):
        """404 response path (bucket truly doesn't exist) must still create the bucket."""
        mock_s3_resource = Mock()
        mock_bucket = Mock()
        mock_bucket.name = "sagemaker-us-west-2-123456789012"
        mock_s3_resource.meta.client.head_bucket.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
        )

        session = Session(boto_session=mock_boto_session)
        session._default_bucket_set_by_sdk = True

        with (
            patch.object(session, "account_id", return_value="123456789012"),
            patch.object(session, "create_bucket_for_not_exist_error") as mock_create,
        ):
            session.general_bucket_check_if_user_has_permission(
                "sagemaker-us-west-2-123456789012",
                mock_s3_resource,
                mock_bucket,
                "us-west-2",
                True,
            )

        mock_create.assert_called_once_with(
            "sagemaker-us-west-2-123456789012", "us-west-2", mock_s3_resource
        )


class TestExpectedBucketOwnerIdIfDefaultBucket:
    """Test the spot-check helper used by Group B S3 operations."""

    @pytest.fixture
    def mock_boto_session(self):
        mock_session = Mock()
        mock_session.region_name = "us-west-2"
        mock_session.client.return_value = Mock()
        mock_session.resource.return_value = Mock()
        return mock_session

    def test_returns_none_for_empty_bucket(self, mock_boto_session):
        session = Session(boto_session=mock_boto_session)
        assert session._get_account_id_if_default_bucket(None) is None
        assert session._get_account_id_if_default_bucket("") is None

    def test_returns_account_id_when_bucket_matches_resolved_default(self, mock_boto_session):
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = "sagemaker-us-west-2-123456789012"
        session._default_bucket_set_by_sdk = True

        with patch.object(session, "account_id", return_value="123456789012"):
            assert (
                session._get_account_id_if_default_bucket("sagemaker-us-west-2-123456789012")
                == "123456789012"
            )

    def test_returns_none_when_bucket_matches_user_override(self, mock_boto_session):
        """User-overridden default buckets may be cross-account, so the spot check
        must NOT fire — only SDK-generated names are vulnerable to squatting.
        """
        session = Session(boto_session=mock_boto_session, default_bucket="my-override")
        session._default_bucket_name_override = "my-override"
        # _default_bucket_set_by_sdk remains False (user chose the name)

        assert session._get_account_id_if_default_bucket("my-override") is None

    def test_returns_none_for_non_default_bucket(self, mock_boto_session):
        """Cross-account flows must not trigger the owner check."""
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = "sagemaker-us-west-2-123456789012"
        session._default_bucket_set_by_sdk = True

        with patch.object(session, "account_id", return_value="123456789012"):
            assert (
                session._get_account_id_if_default_bucket("jumpstart-cache-prod-us-west-2") is None
            )

    def test_guards_derived_default_before_default_bucket_is_resolved(self, mock_boto_session):
        """The gate must not depend on default_bucket() having run: a module that builds
        the derived name itself and goes straight to S3 is still covered. It must also
        not trigger bucket resolution or creation."""
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = None
        session._default_bucket_name_override = None

        with patch.object(session, "account_id", return_value="123456789012"):
            assert (
                session._get_account_id_if_default_bucket("sagemaker-us-west-2-123456789012")
                == "123456789012"
            )
        # No resolution side effects.
        assert session._default_bucket is None
        mock_boto_session.resource.return_value.Bucket.assert_not_called()

    def test_unresolved_default_skips_unrelated_buckets_without_sts(self, mock_boto_session):
        """Buckets that cannot be the derived default never cost an STS call."""
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = None

        with patch.object(session, "account_id") as account_id:
            assert (
                session._get_account_id_if_default_bucket("jumpstart-cache-prod-us-west-2") is None
            )
            assert (
                session._get_account_id_if_default_bucket("sagemaker-us-east-1-123456789012")
                is None
            )
            # Same region prefix but a different account: STS is consulted, then rejected.
            account_id.return_value = "123456789012"
            assert (
                session._get_account_id_if_default_bucket("sagemaker-us-west-2-999999999999")
                is None
            )
        assert account_id.call_count == 1

    def test_unresolved_default_skips_user_override(self, mock_boto_session):
        session = Session(boto_session=mock_boto_session, default_bucket="sagemaker-us-west-2-1")
        session._default_bucket = None

        with patch.object(session, "account_id") as account_id:
            assert session._get_account_id_if_default_bucket("sagemaker-us-west-2-1") is None
        account_id.assert_not_called()

    def test_fails_closed_when_account_id_fails(self, mock_boto_session):
        """If STS fails, the SDK must refuse the derived default bucket rather than
        proceed without the ownership assertion (the previous fail-open behavior left
        the sniping window open whenever STS was unreachable)."""
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = "sagemaker-us-west-2-123456789012"
        session._default_bucket_set_by_sdk = True

        with patch.object(session, "account_id", side_effect=Exception("sts failure")):
            with pytest.raises(DefaultBucketOwnershipError) as error:
                session._get_account_id_if_default_bucket("sagemaker-us-west-2-123456789012")

        # Catchable as both the botocore and the ValueError flavour earlier releases raised.
        assert isinstance(error.value, ClientError)
        assert isinstance(error.value, ValueError)
        assert error.value.response["Error"]["Code"] == "403"
        assert error.value.bucket == "sagemaker-us-west-2-123456789012"
        assert "sts failure" in str(error.value)

    def test_fails_closed_when_account_id_fails_before_resolution(self, mock_boto_session):
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = None

        with patch.object(session, "account_id", side_effect=Exception("sts failure")):
            with pytest.raises(DefaultBucketOwnershipError):
                session._get_account_id_if_default_bucket("sagemaker-us-west-2-123456789012")

    def test_s3_owner_kwargs_wraps_the_gate(self, mock_boto_session):
        session = Session(boto_session=mock_boto_session)
        session._default_bucket = "sagemaker-us-west-2-123456789012"
        session._default_bucket_set_by_sdk = True

        with patch.object(session, "account_id", return_value="123456789012"):
            assert session.s3_owner_kwargs("sagemaker-us-west-2-123456789012") == {
                "ExpectedBucketOwner": "123456789012"
            }
            assert session.s3_owner_kwargs("other-bucket") == {}
            assert session.s3_owner_kwargs(None) == {}


class TestAccountIdCaching:
    def test_account_id_is_cached_per_session(self):
        boto_session = Mock()
        boto_session.region_name = "us-west-2"
        sts = Mock()
        sts.get_caller_identity.return_value = {"Account": "123456789012"}
        boto_session.client.return_value = sts
        boto_session.resource.return_value = Mock()

        session = Session(boto_session=boto_session)
        assert session.account_id() == "123456789012"
        assert session.account_id() == "123456789012"
        assert sts.get_caller_identity.call_count == 1

    def test_account_id_failure_is_not_cached(self):
        boto_session = Mock()
        boto_session.region_name = "us-west-2"
        sts = Mock()
        sts.get_caller_identity.side_effect = [Exception("boom"), {"Account": "123456789012"}]
        boto_session.client.return_value = sts
        boto_session.resource.return_value = Mock()

        session = Session(boto_session=boto_session)
        with pytest.raises(Exception, match="boom"):
            session.account_id()
        assert session.account_id() == "123456789012"
