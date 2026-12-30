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
"""Unit tests for write_env_vars_to_file in the MPI driver utilities."""

from __future__ import absolute_import

import os
from unittest.mock import MagicMock, patch

from sagemaker.train.container_drivers.distributed_drivers.mpi_utils import (
    write_env_vars_to_file,
)


def _written(mock_open_func, mock_file):
    mock_open_func.assert_called_once_with("/etc/environment", "a", encoding="utf-8")
    return "".join(call.args[0] for call in mock_file.write.call_args_list)


class TestWriteEnvVarsToFile:
    """Test write_env_vars_to_file function."""

    @patch("builtins.open", create=True)
    @patch.dict(os.environ, {"TEST_VAR": "test_value", "ANOTHER_VAR": "a=b c"}, clear=True)
    def test_writes_single_line_values(self, mock_open_func):
        mock_file = MagicMock()
        mock_open_func.return_value.__enter__.return_value = mock_file

        write_env_vars_to_file()

        assert _written(mock_open_func, mock_file) == "TEST_VAR=test_value\nANOTHER_VAR=a=b c\n"

    @patch("builtins.open", create=True)
    @patch.dict(
        os.environ,
        {"SINGLE_LINE": "value", "MULTI_LINE": "first\nSECOND=two", "CR_LINE": "a\rb"},
        clear=True,
    )
    def test_skips_multiline_values(self, mock_open_func):
        mock_file = MagicMock()
        mock_open_func.return_value.__enter__.return_value = mock_file

        write_env_vars_to_file()

        assert _written(mock_open_func, mock_file) == "SINGLE_LINE=value\n"

    @patch("builtins.open", create=True)
    @patch.dict(os.environ, {"VALID_NAME": "ok", "BAD-NAME": "x", "1BAD": "y"}, clear=True)
    def test_skips_invalid_names(self, mock_open_func):
        mock_file = MagicMock()
        mock_open_func.return_value.__enter__.return_value = mock_file

        write_env_vars_to_file()

        assert _written(mock_open_func, mock_file) == "VALID_NAME=ok\n"
