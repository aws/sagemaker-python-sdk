"""Regression tests for ModelBuilder with a LocalSession (GH #6603, #6646)."""

from __future__ import absolute_import

from unittest.mock import MagicMock, patch

import boto3
import pytest

from sagemaker.core.helper.session_helper import Session
from sagemaker.core.local.local_session import LocalSession
from sagemaker.serve.mode.function_pointers import Mode
from sagemaker.serve.model_builder import ModelBuilder

ROLE = "arn:aws:iam::123456789012:role/example"


@pytest.fixture
def boto_session():
    return boto3.Session(
        aws_access_key_id="test", aws_secret_access_key="test", region_name="us-east-2"
    )


def _builder(session):
    return ModelBuilder(
        image_uri="example:latest",
        s3_model_data_url="s3://example-bucket/model.tar.gz",
        role_arn=ROLE,
        sagemaker_session=session,
        instance_type="local",
        mode=Mode.LOCAL_CONTAINER,
    )


def test_build_with_local_session_uses_it_for_the_local_model(boto_session):
    """#6603: build() must not need _user_agent_creator on LocalSagemakerClient.
    #6646: the local model must be created in the caller's LocalSession."""
    local_session = LocalSession(boto_session=boto_session, default_bucket="example-bucket")
    assert not hasattr(local_session.sagemaker_client, "_user_agent_creator")
    builder = _builder(local_session)
    with patch("sagemaker.serve.model_builder.resolve_and_validate_role", return_value=ROLE):
        with patch.object(LocalSession, "__init__", side_effect=AssertionError("new session")):
            builder.build(model_name="local-model")
    assert "local-model" in local_session.sagemaker_client._models


def test_build_still_decorates_user_agent_for_regular_sessions(boto_session):
    """#6603: clients that have _user_agent_creator keep the ModelBuilder decoration."""
    session = Session(boto_session=boto_session, default_bucket="example-bucket")
    creator = session.sagemaker_client._user_agent_creator
    original = creator.to_string
    builder = _builder(session)
    with patch("sagemaker.serve.model_builder.resolve_and_validate_role", return_value=ROLE):
        with patch("sagemaker.serve.model_builder.LocalSession", create=True):
            builder.build(model_name="local-model")
    assert creator.to_string is not original
    assert "ModelBuilder" in creator.to_string()


def test_deploy_local_endpoint_reuses_caller_local_session(boto_session):
    """#6646: local endpoint lookup and creation use the caller's LocalSession."""
    local_session = LocalSession(boto_session=boto_session, default_bucket="example-bucket")
    builder = _builder(local_session)
    builder.built_model = MagicMock()
    builder.modes = {str(Mode.LOCAL_CONTAINER): MagicMock()}
    # Attributes build() would normally set.
    builder.model_server = None
    builder.secret_key = None
    builder._serializer = builder._deserializer = None
    with patch("sagemaker.serve.model_builder.LocalEndpoint") as local_endpoint:
        with patch.object(LocalSession, "__init__", side_effect=AssertionError("new session")):
            builder._deploy_local_endpoint(endpoint_name="ep")
    assert local_endpoint.create.call_args.kwargs["local_session"] is local_session


def test_regular_session_gets_local_session_on_its_boto_session(boto_session):
    """#6646: a regular session is wrapped with its own boto session, not the default
    profile, and the builder's session is left unchanged."""
    session = Session(boto_session=boto_session, default_bucket="example-bucket")
    builder = _builder(session)
    local_session = builder._get_local_session()
    assert isinstance(local_session, LocalSession)
    assert local_session.boto_session is boto_session
    assert builder.sagemaker_session is session
