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
"""The pipeline step container ships only ``prompt_optimization`` (no ``sagemaker``
package): the staged tarball must import ``job_runner`` the way the step bootstrap
does, with every ``sagemaker`` module missing."""

from __future__ import absolute_import

import io
import subprocess
import sys
import tarfile
import textwrap

from sagemaker.train.prompt_optimization.pipeline_graph import package_tarball

# The bootstrap's import, minus the pip install, with ``sagemaker`` made unimportable.
_CONTAINER = textwrap.dedent(
    """
    import importlib.abc, sys, types

    class NoSageMaker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "sagemaker" or name.startswith("sagemaker."):
                raise ModuleNotFoundError("No module named %r" % name)

    for name in [m for m in sys.modules if m == "sagemaker" or m.startswith("sagemaker.")]:
        del sys.modules[name]
    sys.meta_path.insert(0, NoSageMaker())
    root = sys.argv[1]
    sys.path.insert(0, root)
    pkg = types.ModuleType("smtrain")
    pkg.__path__ = [root]
    sys.modules["smtrain"] = pkg
    from smtrain.prompt_optimization import job_runner, run, telemetry

    assert telemetry._DISABLED and telemetry.FEATURE is None
    wrapped = telemetry.emitter("x", [("y", telemetry.T.ATTR_CALL)])(len)
    assert wrapped is len
    print("ok")
    """
)


def test_the_step_tarball_imports_without_the_sagemaker_package(tmp_path):
    with tarfile.open(fileobj=io.BytesIO(package_tarball())) as tar:
        tar.extractall(tmp_path)
    out = subprocess.run(
        [sys.executable, "-c", _CONTAINER, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
