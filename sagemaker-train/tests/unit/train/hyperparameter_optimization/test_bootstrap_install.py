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
"""The job installs syne-tune from its hash-checked wheel, before anything else."""

import re
from unittest.mock import patch

from sagemaker.train.hyperparameter_optimization import _bootstrap, optimizer

WHEELS = ["/code/wheels/sagemaker_core-3.0.0-py3-none-any.whl"]


def _run_install(requirements, wheels=()):
    calls = []

    def record(args, check):
        assert check is True
        if "-r" in args:
            with open(args[args.index("-r") + 1], encoding="utf-8") as handle:
                calls.append((list(args), handle.read()))
        else:
            calls.append((list(args), None))

    with (
        patch.object(_bootstrap.subprocess, "run", side_effect=record),
        patch.object(_bootstrap, "check_dependencies"),
    ):
        _bootstrap.install_dependencies(list(wheels), requirements)
    return calls


def test_the_launcher_and_the_job_pin_the_same_syne_tune():
    assert optimizer.SYNE_TUNE_REQUIREMENT == _bootstrap.SYNE_TUNE_REQUIREMENT
    assert _bootstrap.SYNE_TUNE_REQUIREMENT == "syne-tune==0.16.0"
    assert re.fullmatch(r"[0-9a-f]{64}", _bootstrap.SYNE_TUNE_WHEEL_SHA256)


def test_syne_tune_is_installed_first_from_its_hashed_wheel():
    calls = _run_install(["sagemaker-core==3.0.0", _bootstrap.SYNE_TUNE_REQUIREMENT])
    args, requirements_file = calls[0]
    assert ["--no-deps", "--only-binary=:all:", "--require-hashes"] == [
        a for a in args if a in ("--no-deps", "--only-binary=:all:", "--require-hashes")
    ]
    assert requirements_file == (
        f"{_bootstrap.SYNE_TUNE_REQUIREMENT} "
        f"--hash=sha256:{_bootstrap.SYNE_TUNE_WHEEL_SHA256}\n"
    )
    # The next install resolves the rest, and finds syne-tune already there.
    assert calls[1][0][-2:] == ["sagemaker-core==3.0.0", _bootstrap.SYNE_TUNE_REQUIREMENT]


def test_the_staged_wheels_still_install_after_syne_tune():
    calls = _run_install([_bootstrap.SYNE_TUNE_REQUIREMENT], wheels=WHEELS)
    assert len(calls) == 3
    assert "--require-hashes" in calls[0][0]
    assert WHEELS[0] in calls[1][0]
    assert calls[2][0][-2:] == ["--no-deps", WHEELS[0]]


def test_the_hashed_requirements_file_is_removed():
    seen = []

    def record(args, check):
        seen.append(args[args.index("-r") + 1])

    with patch.object(_bootstrap.subprocess, "run", side_effect=record):
        _bootstrap.install_hashed("syne-tune==0.16.0", "0" * 64)
    assert seen and not _bootstrap.os.path.exists(seen[0])


def test_no_hashed_install_without_syne_tune():
    calls = _run_install(["sagemaker-core==3.0.0"])
    assert len(calls) == 1
    assert "--require-hashes" not in calls[0][0]
