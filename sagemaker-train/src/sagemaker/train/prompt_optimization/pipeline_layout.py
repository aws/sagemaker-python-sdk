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
"""SDK-free pieces of the pipeline layout: step names, state files, container paths and the S3 layout.

The step containers import this module through ``job_runner`` and have no
``sagemaker`` package, so nothing here imports the SDK at module level.
``pipeline_graph`` re-exports everything for the orchestrator.
"""

from __future__ import absolute_import

import datetime
import re
import uuid
from typing import Any, Dict, List, Optional

# --- step names (design 3.1, D9); they depend only on the target kind ----- #
TARGET_MODEL = "Model"  # backups: Model2, Model3, ...
TARGET_CONFIG = "EndpointConfig"
TARGET_ENDPOINT = "Endpoint"
PREP = "Prepare"
OPTIMIZE = "PromptOptimization"
FINALIZE = "Finalize"
EVAL_INITIAL = "EvaluateInitial"
EVAL_OPTIMIZED = "EvaluateOptimized"
DELETE = "Release"

# The job_runner group each of our ProcessingSteps runs (``--phases``); the group
# also names the step's job (``apo-<group>-...``), unchanged by the D9 renames.
STEP_GROUPS: Dict[str, str] = {
    PREP: "prep",
    OPTIMIZE: "optimize",
    FINALIZE: "finalize",
    DELETE: "delete",
}
# The eval step of each prompt key (``initial`` / ``optimized``).
EVAL_STEPS: Dict[str, str] = {"initial": EVAL_INITIAL, "optimized": EVAL_OPTIMIZED}
# Step names of runs started before D9; the state readers accept them for one release.
LEGACY_STEP_NAMES: Dict[str, str] = {
    "target-model": TARGET_MODEL,
    "target-config": TARGET_CONFIG,
    "target-endpoint": TARGET_ENDPOINT,
    "prep": PREP,
    "optimize": OPTIMIZE,
    "finalize": FINALIZE,
    "eval-initial": EVAL_INITIAL,
    "eval-optimized": EVAL_OPTIMIZED,
    "delete": DELETE,
}


def model_step_name(index: int) -> str:
    """``Model`` for the primary container, ``Model2``, ``Model3``... for backups."""
    return TARGET_MODEL if index == 0 else "%s%d" % (TARGET_MODEL, index + 1)


def canonical_step_name(name: str) -> str:
    """A step name in the D9 form.

    A pre-D9 name (``prep``, ``target-model-1``...) maps to its new one.
    """
    if name in LEGACY_STEP_NAMES:
        return LEGACY_STEP_NAMES[name]
    if name.startswith("target-model-") and name[len("target-model-") :].isdigit():
        return model_step_name(int(name[len("target-model-") :]))
    return name


# --- runtime caps (design 3.2, Req 11.2): our ProcessingSteps get 30 minutes --- #
SHORT_STEP_CAP_S = 30 * 60
STEP_CAPS_S: Dict[str, int] = {
    PREP: SHORT_STEP_CAP_S,
    OPTIMIZE: SHORT_STEP_CAP_S,  # mock; "container" uses CONTAINER_OPTIMIZE_CAP_S
    FINALIZE: SHORT_STEP_CAP_S,
    DELETE: SHORT_STEP_CAP_S,
}
# optimize_step="container": the step waits on a real APO job (56-135 min seen live).
CONTAINER_OPTIMIZE_CAP_S = 6 * 3600
# The container gives up on APO this long before its own cap, stopping the job,
# so a timed-out step never leaves the APO job running.
CONTAINER_APO_MARGIN_S = 20 * 60

# --- state outputs (design 3.3) ------------------------------------------- #
STATE_OUTPUT = "state"
STATE_LOCAL_PATH = "/opt/ml/processing/state"
STATE_FILES: Dict[str, str] = {
    PREP: "prep.json",
    OPTIMIZE: "optimize.json",
    FINALIZE: "summary.json",
}
# The same files keyed by job_runner group (what a step container knows).
GROUP_STATE_FILES: Dict[str, str] = {STEP_GROUPS[step]: f for step, f in STATE_FILES.items()}

# --- container layout ------------------------------------------------------ #
CODE_LOCAL_PATH = "/opt/ml/processing/code"
CONFIG_LOCAL_PATH = "/opt/ml/processing/config"
BOOTSTRAP_NAME = "bootstrap.py"
SOURCE_NAME = "source.tar.gz"


def _is_var(part: Any) -> bool:
    """True for a pipeline expression.

    The step containers have no ``sagemaker`` package, so the SDK is only imported when a part is
    not a plain string.
    """
    if isinstance(part, (str, bytes)):
        return False
    try:
        from sagemaker.core.helper.pipeline_variable import PipelineVariable
    except ImportError:  # pragma: no cover -- container without the SDK
        return False
    return isinstance(part, PipelineVariable)


Part = Any


def s3_join(*parts: Part) -> Any:
    """``/``-join path parts: a plain string, or a ``Join`` when a part is an expression."""
    clean: List[Part] = []
    for index, part in enumerate(parts):
        if _is_var(part):
            clean.append(part)
            continue
        text = str(part)
        text = text.rstrip("/") if index == 0 else text.strip("/")
        if text:
            clean.append(text)
    if any(_is_var(p) for p in clean):
        from sagemaker.core.workflow.functions import Join

        return Join(on="/", values=clean)
    return "/".join(clean)


# --- run ids (contract: ``po-<yyyymmdd>-<8 hex>``) ---------------------------- #
RUN_ID_PATTERN = re.compile(r"^po-[0-9]{8}-[0-9a-f]{8}$")
# Every file of a run lives under ``<s3_base>/prompt-optimization/<run id>/``.
RUN_ROOT = "prompt-optimization"


def new_run_id(now: Optional[datetime.datetime] = None, token: Optional[str] = None) -> str:
    """A fresh run id ``po-<yyyymmdd>-<8 hex>`` (UTC date)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    token = token or uuid.uuid4().hex[:8]
    return "po-%s-%s" % (now.strftime("%Y%m%d"), token)


# APO job names: at most 63 characters (Bedrock job-name limit; unverified for APO).
APO_JOB_NAME_MAX = 63
# A resubmit appends "-r" + 12 characters of the replaced job's id.
_APO_RESUBMIT_SUFFIX = 2 + 12


def apo_job_base_name(project_name: Optional[str], run_id: Optional[str]) -> str:
    """``apo-<project>-<run id>``: the APO job name of a run's first attempt.

    The run id is always kept whole (it makes the name unique per run); only the
    project part is cut, so that the base plus a resubmit suffix
    (:func:`apo_resubmit_name`) stays within :data:`APO_JOB_NAME_MAX`.
    """
    run = re.sub(r"[^A-Za-z0-9-]+", "-", str(run_id or "run")).strip("-") or "run"
    room = APO_JOB_NAME_MAX - _APO_RESUBMIT_SUFFIX - len("apo--") - len(run)
    project = re.sub(r"[^A-Za-z0-9-]+", "-", str(project_name or "")).strip("-")
    project = re.sub(r"-{2,}", "-", project)[: max(room, 0)].rstrip("-")
    if not project:
        return ("apo-%s" % run)[: APO_JOB_NAME_MAX - _APO_RESUBMIT_SUFFIX]
    return "apo-%s-%s" % (project, run)


def apo_resubmit_name(base_name: str, replaced_job_arn: str) -> str:
    """The name of a resubmit that replaces ``replaced_job_arn``."""
    return "%s-r%s" % (base_name, str(replaced_job_arn).rsplit("/", 1)[-1][:12])


def is_apo_job_of(job_name: str, base_name: str) -> bool:
    """True for the run's own APO job: the base name or one of its resubmits."""
    name = str(job_name or "")
    return name == base_name or (
        name.startswith(base_name + "-r") and len(name) <= len(base_name) + _APO_RESUBMIT_SUFFIX
    )


class S3Layout:
    """Every S3 path of the pipeline under the project's ``s3_base`` (design 3.5).

    One prefix per run, ``run_prefix(run_id)`` =
    ``<s3_base>/prompt-optimization/<run id>/``: its ``config/``, each step's
    ``state/<step>/``, the APO job's ``apo/input.jsonl`` and ``apo/out/``, the eval
    datasets and the eval jobs' outputs (``eval/<key>/``). Only the step code, which
    many runs share, sits outside it (``apo-pipeline/code/<sha256>``).
    """

    def __init__(self, s3_base: str):
        base = (s3_base or "").rstrip("/")
        if not base.startswith("s3://"):
            raise ValueError("[PySDK Error] pipeline mode needs s3_base ('s3://bucket/prefix')")
        self.base = base
        self.bucket, _, self.prefix = base[len("s3://") :].partition("/")

    def key(self, uri: str) -> str:
        """The object key of an ``s3://`` URI in this layout's bucket."""
        return uri[len("s3://") :].partition("/")[2]

    def code_uri(self, sha256: str) -> str:
        """Content-addressed step code prefix (one per code version, shared by runs)."""
        return s3_join(self.base, "apo-pipeline", "code", sha256)

    def run_root(self, run_id: Part):
        """``<s3_base>/prompt-optimization/<run id>`` (no trailing slash)."""
        return s3_join(self.base, RUN_ROOT, run_id)

    def run_prefix(self, run_id: Part):
        """``run_root`` with its trailing slash: the contract's ``run_prefix``."""
        return _with_slash(self.run_root(run_id))

    def config_uri(self, run_id: Part):
        """Prefix holding the run's ``config.json`` (the ``ConfigUri`` value)."""
        return s3_join(self.base, RUN_ROOT, run_id, "config")

    def state_prefix(self, run_id: Part, step: str):
        """Where a step's ``state`` output (its PropertyFile) lands."""
        return s3_join(self.base, RUN_ROOT, run_id, "state", step)

    def apo_paths(self, run_id: Part):
        """``(input.jsonl, out/)`` of the run's APO job (mock or real)."""
        out = _with_slash(s3_join(self.base, RUN_ROOT, run_id, "apo", "out"))
        return s3_join(self.base, RUN_ROOT, run_id, "apo", "input.jsonl"), out

    def eval_paths(self, run_id: Part):
        """``{key: output base}`` of the two eval jobs (JobStep appends the execution id)."""
        return {
            key: s3_join(self.base, RUN_ROOT, run_id, "eval", key)
            for key in ("initial", "optimized")
        }

    def results_uri(self, run_id: Part):
        """``results.json`` at the run prefix (written by ``Finalize``)."""
        return s3_join(self.base, RUN_ROOT, run_id, "results.json")


def _with_slash(uri: Any) -> Any:
    if isinstance(uri, str):
        return uri + "/"
    from sagemaker.core.workflow.functions import Join

    return Join(on="", values=[uri, "/"])
