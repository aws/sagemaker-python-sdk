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
"""Unit tests for _utils module."""

from __future__ import absolute_import

import pytest
import os
import tarfile
import tempfile
from unittest.mock import Mock, PropertyMock, patch

from sagemaker.mlops.workflow._utils import (
    FRAMEWORK_VERSION,
    INSTANCE_TYPE,
    REPACK_SCRIPT,
    REPACK_SCRIPT_LAUNCHER,
    LAUNCH_REPACK_SCRIPT_CMD,
    STAGED_SOURCE_DIR_SUFFIX,
    _RepackModelStep,
)


class TestConstants:
    """Tests for module constants."""

    def test_framework_version(self):
        """Test FRAMEWORK_VERSION constant."""
        assert FRAMEWORK_VERSION == "1.2-1"

    def test_instance_type(self):
        """Test INSTANCE_TYPE constant."""
        assert INSTANCE_TYPE == "ml.m5.large"

    def test_repack_script(self):
        """Test REPACK_SCRIPT constant."""
        assert REPACK_SCRIPT == "_repack_model.py"

    def test_repack_script_launcher(self):
        """Test REPACK_SCRIPT_LAUNCHER constant."""
        assert REPACK_SCRIPT_LAUNCHER == "_repack_script_launcher.sh"

    def test_launch_repack_script_cmd(self):
        """Test LAUNCH_REPACK_SCRIPT_CMD contains expected content."""
        assert "#!/bin/bash" in LAUNCH_REPACK_SCRIPT_CMD
        assert "python _repack_model.py" in LAUNCH_REPACK_SCRIPT_CMD
        assert "--inference_script" in LAUNCH_REPACK_SCRIPT_CMD
        assert "--model_archive" in LAUNCH_REPACK_SCRIPT_CMD
        assert "--source_dir" in LAUNCH_REPACK_SCRIPT_CMD


class TestRepackModelStep:
    """Tests for _RepackModelStep class."""

    @pytest.fixture
    def mock_session(self):
        session = Mock()
        session.boto_region_name = "us-west-2"
        return session

    @pytest.fixture
    def temp_entry_point(self):
        """Create a temporary entry point file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("# Test entry point\n")
            temp_path = f.name
        yield temp_path
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # Note: Full integration test of _RepackModelStep.__init__ is complex due to
    # TrainingStep validation. The other tests cover the key functionality.

    def test_init_with_display_name_and_description(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with display name and description."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        display_name="Repack Display",
                        description="Repack Description",
                    )

                    # Verify super().__init__ was called with display_name and description
                    mock_super.assert_called_once()
                    call_kwargs = mock_super.call_args[1]
                    assert call_kwargs["display_name"] == "Repack Display"
                    assert call_kwargs["description"] == "Repack Description"

    def test_init_with_source_dir(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with source_dir."""
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
                with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                    with patch(
                        "sagemaker.mlops.workflow._utils.TrainingStep.__init__"
                    ) as mock_super:
                        mock_retrieve.return_value = "sklearn-image:latest"
                        mock_trainer_instance = Mock()
                        mock_trainer_instance.train = Mock(return_value=Mock())
                        mock_trainer.return_value = mock_trainer_instance
                        mock_super.return_value = None

                        step = _RepackModelStep(
                            name="repack-step",
                            sagemaker_session=mock_session,
                            role="arn:aws:iam::123456789012:role/SageMakerRole",
                            model_data="s3://bucket/model.tar.gz",
                            entry_point=temp_entry_point,
                            source_dir=temp_dir,
                        )

                        assert step._source_dir == temp_dir

    def test_init_with_requirements(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with requirements."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    step = _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        requirements="requirements.txt",
                    )

                    assert step._requirements == "requirements.txt"

    def test_init_with_networking(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with networking config."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        subnets=["subnet-123"],
                        security_group_ids=["sg-123"],
                    )

                    # Verify ModelTrainer was called with networking config
                    mock_trainer.assert_called_once()
                    call_kwargs = mock_trainer.call_args[1]
                    assert call_kwargs["networking"] is not None

    def test_init_with_custom_instance_type(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with custom instance type."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        instance_type="ml.p3.2xlarge",
                    )

                    # Verify image_uris.retrieve was called with custom instance type
                    mock_retrieve.assert_called_once()
                    call_kwargs = mock_retrieve.call_args[1]
                    assert call_kwargs["instance_type"] == "ml.p3.2xlarge"

    def test_init_threads_volume_kms_key_id_to_compute(self, mock_session, temp_entry_point):
        """GH #6536: volume_kms_key_id must be applied to the repack job's Compute
        (ResourceConfig.VolumeKmsKeyId) and consumed here rather than forwarded to
        ModelTrainer."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        volume_kms_key_id="arn:aws:kms:us-west-2:111122223333:key/abc",
                    )

                    mock_trainer.assert_called_once()
                    call_kwargs = mock_trainer.call_args[1]
                    assert (
                        call_kwargs["compute"].volume_kms_key_id
                        == "arn:aws:kms:us-west-2:111122223333:key/abc"
                    )
                    # Consumed by Compute, not forwarded to ModelTrainer as a stray kwarg.
                    assert "volume_kms_key_id" not in call_kwargs

    def test_init_without_volume_kms_key_id_leaves_compute_unset(
        self, mock_session, temp_entry_point
    ):
        """Omitting volume_kms_key_id must leave Compute.volume_kms_key_id unset so the
        repack job's ResourceConfig carries no VolumeKmsKeyId (legacy behavior)."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                    )

                    mock_trainer.assert_called_once()
                    compute = mock_trainer.call_args[1]["compute"]
                    assert compute.volume_kms_key_id is None

    def test_init_with_depends_on(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with depends_on."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        depends_on=["step1", "step2"],
                    )

                    # Verify super().__init__ was called with depends_on
                    mock_super.assert_called_once()
                    call_kwargs = mock_super.call_args[1]
                    assert call_kwargs["depends_on"] == ["step1", "step2"]

    def test_init_with_retry_policies(self, mock_session, temp_entry_point):
        """Test _RepackModelStep initialization with retry_policies."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    from sagemaker.mlops.workflow.retry import RetryPolicy

                    retry_policy = RetryPolicy(max_attempts=3)

                    _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                        retry_policies=[retry_policy],
                    )

                    # Verify super().__init__ was called with retry_policies
                    mock_super.assert_called_once()
                    call_kwargs = mock_super.call_args[1]
                    assert call_kwargs["retry_policies"] == [retry_policy]

    def test_establish_source_dir_creates_temp_dir(self, mock_session, temp_entry_point):
        """Test _establish_source_dir creates temporary directory."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    step = _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                    )

                    # When source_dir is None, it should be created
                    assert step._source_dir is not None
                    assert os.path.exists(step._source_dir)

    def test_inject_repack_script_local_source_dir(self, mock_session, temp_entry_point):
        """Test _inject_repack_script_and_launcher with local source_dir.

        The helper files land in the SDK-owned staging copy, not in the
        caller-provided ``source_dir`` (see issue #6481).
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
                with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                    with patch(
                        "sagemaker.mlops.workflow._utils.TrainingStep.__init__"
                    ) as mock_super:
                        mock_retrieve.return_value = "sklearn-image:latest"
                        mock_trainer_instance = Mock()
                        mock_trainer_instance.train = Mock(return_value=Mock())
                        mock_trainer.return_value = mock_trainer_instance
                        mock_super.return_value = None

                        step = _RepackModelStep(
                            name="repack-step",
                            sagemaker_session=mock_session,
                            role="arn:aws:iam::123456789012:role/SageMakerRole",
                            model_data="s3://bucket/model.tar.gz",
                            entry_point=temp_entry_point,
                            source_dir=temp_dir,
                        )

                        # Verify repack script and launcher were created in the staged copy
                        staged_dir = step._staged_source_dir
                        assert staged_dir != temp_dir
                        repack_script_path = os.path.join(staged_dir, REPACK_SCRIPT)
                        launcher_path = os.path.join(staged_dir, REPACK_SCRIPT_LAUNCHER)

                        assert os.path.exists(repack_script_path)
                        assert os.path.exists(launcher_path)

                        # ... and that the caller's directory is untouched
                        assert not os.path.exists(os.path.join(temp_dir, REPACK_SCRIPT))
                        assert not os.path.exists(os.path.join(temp_dir, REPACK_SCRIPT_LAUNCHER))

                        # Verify launcher content
                        with open(launcher_path, "r") as f:
                            content = f.read()
                            assert "#!/bin/bash" in content
                            assert "python _repack_model.py" in content

                        # Regression for issue #3762: the launcher is a bash script that runs
                        # in a Linux container, so it must use LF endings. NOTE: this raw-bytes
                        # check only actually catches the bug on a Windows host (on Linux/mac the
                        # old code already emitted LF); the host-independent guard is
                        # test_inject_repack_launcher_opened_with_lf_newline below.
                        with open(launcher_path, "rb") as f:
                            raw = f.read()
                        assert b"\r\n" not in raw

    def test_inject_repack_launcher_opened_with_lf_newline(self, mock_session, temp_entry_point):
        """Regression for #3762: launcher must be opened with newline="\\n".

        On Windows, text-mode ``open(..., "w")`` translates ``\\n`` to ``\\r\\n``, which
        corrupts the bash launcher when it later runs in the Linux repack container. This
        asserts the fix (``newline="\\n"``) is in place independently of the test host OS.
        """
        real_open = open
        launcher_open_calls = []

        def tracking_open(file, mode="r", *args, **kwargs):
            if str(file).endswith(REPACK_SCRIPT_LAUNCHER) and "w" in mode:
                launcher_open_calls.append(kwargs.get("newline"))
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
                with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                    with patch(
                        "sagemaker.mlops.workflow._utils.TrainingStep.__init__"
                    ) as mock_super:
                        with patch("builtins.open", side_effect=tracking_open):
                            mock_retrieve.return_value = "sklearn-image:latest"
                            mock_trainer_instance = Mock()
                            mock_trainer_instance.train = Mock(return_value=Mock())
                            mock_trainer.return_value = mock_trainer_instance
                            mock_super.return_value = None

                            _RepackModelStep(
                                name="repack-step",
                                sagemaker_session=mock_session,
                                role="arn:aws:iam::123456789012:role/SageMakerRole",
                                model_data="s3://bucket/model.tar.gz",
                                entry_point=temp_entry_point,
                                source_dir=temp_dir,
                            )

        assert launcher_open_calls, "launcher file was never opened for writing"
        assert all(nl == "\n" for nl in launcher_open_calls), (
            "launcher must be opened with newline='\\n' to keep LF endings, "
            f"got {launcher_open_calls}"
        )

    def test_inject_repack_launcher_opened_with_lf_newline_s3_source_dir(
        self, mock_session, temp_entry_point
    ):
        """Regression for #3762 on the S3 source_dir branch.

        The S3 path downloads, extracts, and rewrites the source tarball; the launcher it
        writes into the extracted dir must also use ``newline="\\n"``. Mirrors
        ``test_inject_repack_launcher_opened_with_lf_newline`` for the other code branch.
        """
        real_open = open
        launcher_open_calls = []

        def tracking_open(file, mode="r", *args, **kwargs):
            if str(file).endswith(REPACK_SCRIPT_LAUNCHER) and "w" in mode:
                launcher_open_calls.append(kwargs.get("newline"))
            return real_open(file, mode, *args, **kwargs)

        def fake_download(source_dir, dest_path, session):
            # Write a minimal valid .tar.gz so the real tarfile extraction succeeds.
            with tempfile.TemporaryDirectory() as seed:
                seed_file = os.path.join(seed, "dummy.txt")
                with real_open(seed_file, "w") as fh:
                    fh.write("seed")
                with tarfile.open(dest_path, "w:gz") as t:
                    t.add(seed_file, arcname="dummy.txt")

        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    with patch(
                        "sagemaker.mlops.workflow._utils.download_file_from_url",
                        side_effect=fake_download,
                    ):
                        with patch("sagemaker.mlops.workflow._utils._save_model"):
                            with patch("builtins.open", side_effect=tracking_open):
                                mock_retrieve.return_value = "sklearn-image:latest"
                                mock_trainer_instance = Mock()
                                mock_trainer_instance.train = Mock(return_value=Mock())
                                mock_trainer.return_value = mock_trainer_instance
                                mock_super.return_value = None

                                _RepackModelStep(
                                    name="repack-step",
                                    sagemaker_session=mock_session,
                                    role="arn:aws:iam::123456789012:role/SageMakerRole",
                                    model_data="s3://bucket/model.tar.gz",
                                    entry_point=temp_entry_point,
                                    source_dir="s3://bucket/source.tar.gz",
                                )

        assert launcher_open_calls, "launcher file was never opened for writing (S3 branch)"
        assert all(nl == "\n" for nl in launcher_open_calls), (
            "launcher must be opened with newline='\\n' to keep LF endings, "
            f"got {launcher_open_calls}"
        )

    def test_caller_source_dir_not_modified(self, mock_session, temp_entry_point):
        """Regression for #6481: the caller's source_dir must never be written to.

        The constructor used to drop ``_repack_model.py`` and
        ``_repack_script_launcher.sh`` into the caller-provided directory, and
        every ``arguments`` access did it again.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, "inference.py"), "w") as fh:
                fh.write("def model_fn(model_dir):\n    return model_dir\n")
            original_files = set(os.listdir(temp_dir))

            with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
                with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                    with patch(
                        "sagemaker.mlops.workflow._utils.TrainingStep.__init__"
                    ) as mock_super:
                        mock_retrieve.return_value = "sklearn-image:latest"
                        mock_trainer_instance = Mock()
                        mock_trainer_instance.train = Mock(return_value=Mock())
                        mock_trainer.return_value = mock_trainer_instance
                        mock_super.return_value = None

                        step = _RepackModelStep(
                            name="repack-step",
                            sagemaker_session=mock_session,
                            role="arn:aws:iam::123456789012:role/SageMakerRole",
                            model_data="s3://bucket/model.tar.gz",
                            entry_point=temp_entry_point,
                            source_dir=temp_dir,
                        )

                        assert set(os.listdir(temp_dir)) == original_files

                        # Serializing the step, repeatedly, must not touch it either
                        with patch(
                            "sagemaker.mlops.workflow._utils.TrainingStep.arguments",
                            new_callable=PropertyMock,
                            return_value={},
                        ):
                            step.arguments
                            step.arguments

                        assert set(os.listdir(temp_dir)) == original_files
                        # the staged copy carries both helper files and the caller's code
                        assert set(os.listdir(step._staged_source_dir)) == original_files | {
                            REPACK_SCRIPT,
                            REPACK_SCRIPT_LAUNCHER,
                        }

    def test_staging_happens_once(self, mock_session, temp_entry_point):
        """Regression for #6481: repeated ``arguments`` access must not re-stage."""
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
                with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                    with patch(
                        "sagemaker.mlops.workflow._utils.TrainingStep.__init__"
                    ) as mock_super:
                        mock_retrieve.return_value = "sklearn-image:latest"
                        mock_trainer_instance = Mock()
                        mock_trainer_instance.train = Mock(return_value=Mock())
                        mock_trainer.return_value = mock_trainer_instance
                        mock_super.return_value = None

                        step = _RepackModelStep(
                            name="repack-step",
                            sagemaker_session=mock_session,
                            role="arn:aws:iam::123456789012:role/SageMakerRole",
                            model_data="s3://bucket/model.tar.gz",
                            entry_point=temp_entry_point,
                            source_dir=temp_dir,
                        )
                        staged_dir = step._staged_source_dir

                        with patch(
                            "sagemaker.mlops.workflow._utils.TrainingStep.arguments",
                            new_callable=PropertyMock,
                            return_value={},
                        ):
                            with patch.object(
                                step, "_inject_repack_script_and_launcher"
                            ) as mock_inject:
                                step.arguments
                                step.arguments

                        mock_inject.assert_not_called()
                        assert step._staged_source_dir == staged_dir

    def test_s3_source_dir_staged_to_new_key(self, mock_session, temp_entry_point):
        """Regression for #6481: an s3:// source_dir must not be overwritten.

        The original archive is read, and the archive carrying the repack helper
        files is uploaded under a new key next to it.
        """
        source_dir_uri = "s3://caller-bucket/caller/prefix/sourcedir.tar.gz"

        def fake_download(source_dir, dest_path, session):
            with tempfile.TemporaryDirectory() as seed:
                seed_file = os.path.join(seed, "inference.py")
                with open(seed_file, "w") as fh:
                    fh.write("def model_fn(model_dir):\n    return model_dir\n")
                with tarfile.open(dest_path, "w:gz") as t:
                    t.add(seed_file, arcname="inference.py")

        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    with patch(
                        "sagemaker.mlops.workflow._utils.download_file_from_url",
                        side_effect=fake_download,
                    ):
                        with patch(
                            "sagemaker.mlops.workflow._utils._save_model"
                        ) as mock_save_model:
                            mock_retrieve.return_value = "sklearn-image:latest"
                            mock_trainer_instance = Mock()
                            mock_trainer_instance.train = Mock(return_value=Mock())
                            mock_trainer.return_value = mock_trainer_instance
                            mock_super.return_value = None

                            step = _RepackModelStep(
                                name="repack-step",
                                sagemaker_session=mock_session,
                                role="arn:aws:iam::123456789012:role/SageMakerRole",
                                model_data="s3://bucket/model.tar.gz",
                                entry_point=temp_entry_point,
                                source_dir=source_dir_uri,
                            )

        mock_save_model.assert_called_once()
        upload_target = mock_save_model.call_args[0][0]
        assert upload_target != source_dir_uri
        assert upload_target == (
            "s3://caller-bucket/caller/prefix/sourcedir" + STAGED_SOURCE_DIR_SUFFIX
        )
        assert step._staged_source_dir == upload_target
        # the caller's URI is still what the repack script is told about
        assert step._source_dir == source_dir_uri

    _SOURCE_CMK = "arn:aws:kms:us-west-2:111122223333:key/00000000-0000-0000-0000-000000000000"

    @staticmethod
    def _fake_source_download(source_dir, dest_path, session):
        with tempfile.TemporaryDirectory() as seed:
            seed_file = os.path.join(seed, "inference.py")
            with open(seed_file, "w") as fh:
                fh.write("def model_fn(model_dir):\n    return model_dir\n")
            with tarfile.open(dest_path, "w:gz") as t:
                t.add(seed_file, arcname="inference.py")

    def _build_step_with_s3_source(self, session, entry_point, **step_kwargs):
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer"):
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    with patch(
                        "sagemaker.mlops.workflow._utils.download_file_from_url",
                        side_effect=self._fake_source_download,
                    ):
                        mock_retrieve.return_value = "sklearn-image:latest"
                        mock_super.return_value = None
                        return _RepackModelStep(
                            name="repack-step",
                            sagemaker_session=session,
                            role="arn:aws:iam::123456789012:role/SageMakerRole",
                            model_data="s3://bucket/model.tar.gz",
                            entry_point=entry_point,
                            source_dir="s3://caller-bucket/caller/prefix/sourcedir.tar.gz",
                            **step_kwargs,
                        )

    def test_s3_source_dir_staged_with_source_kms_key(self, mock_session, temp_entry_point):
        """GH #6649: the staged source archive must be encrypted with source_kms_key."""
        with patch("sagemaker.mlops.workflow._utils._save_model") as mock_save_model:
            self._build_step_with_s3_source(
                mock_session, temp_entry_point, source_kms_key=self._SOURCE_CMK
            )
        mock_save_model.assert_called_once()
        assert mock_save_model.call_args.kwargs["kms_key"] == self._SOURCE_CMK

    def test_s3_source_dir_staged_without_source_kms_key(self, mock_session, temp_entry_point):
        """Omitting source_kms_key keeps the previous behavior (kms_key=None)."""
        with patch("sagemaker.mlops.workflow._utils._save_model") as mock_save_model:
            self._build_step_with_s3_source(mock_session, temp_entry_point)
        mock_save_model.assert_called_once()
        assert mock_save_model.call_args.kwargs["kms_key"] is None

    def test_s3_source_dir_staging_passes_bucket_policy_requiring_cmk(
        self, mock_session, temp_entry_point
    ):
        """GH #6649: a bucket policy that requires a specific CMK must accept the staged
        upload. Runs the real _save_model and checks the PUT the way such a policy does."""
        mock_session.settings.encrypt_repacked_artifacts = True
        mock_session._get_account_id_if_default_bucket.return_value = None
        s3_object = mock_session.boto_session.resource.return_value.Object.return_value

        def bucket_policy_requiring_cmk(path, ExtraArgs=None):
            extra_args = ExtraArgs or {}
            if extra_args.get("SSEKMSKeyId") != self._SOURCE_CMK:
                raise PermissionError(
                    "AccessDenied: s3:x-amz-server-side-encryption-aws-kms-key-id"
                )

        s3_object.upload_file.side_effect = bucket_policy_requiring_cmk

        self._build_step_with_s3_source(
            mock_session, temp_entry_point, source_kms_key=self._SOURCE_CMK
        )
        _, kwargs = s3_object.upload_file.call_args
        assert kwargs["ExtraArgs"] == {
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": self._SOURCE_CMK,
        }

        # Without the key the same policy rejects the upload, as reported in the issue.
        with pytest.raises(PermissionError):
            self._build_step_with_s3_source(mock_session, temp_entry_point)

    def test_properties_returns_parent_properties(self, mock_session, temp_entry_point):
        """Test properties returns parent class properties."""
        with patch("sagemaker.mlops.workflow._utils.image_uris.retrieve") as mock_retrieve:
            with patch("sagemaker.train.ModelTrainer") as mock_trainer:
                with patch("sagemaker.mlops.workflow._utils.TrainingStep.__init__") as mock_super:
                    mock_retrieve.return_value = "sklearn-image:latest"
                    mock_trainer_instance = Mock()
                    mock_trainer_instance.train = Mock(return_value=Mock())
                    mock_trainer.return_value = mock_trainer_instance
                    mock_super.return_value = None

                    step = _RepackModelStep(
                        name="repack-step",
                        sagemaker_session=mock_session,
                        role="arn:aws:iam::123456789012:role/SageMakerRole",
                        model_data="s3://bucket/model.tar.gz",
                        entry_point=temp_entry_point,
                    )

                    # Set _properties to test
                    step._properties = Mock()
                    step._properties.TrainingJobName = "test-job"

                    assert step.properties.TrainingJobName == "test-job"
