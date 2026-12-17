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
"""``PromptOptimizationEvalConfig``: whether and how a run scores its prompts.

Its presence on ``PromptOptimizer.evaluation`` switches evaluation on: the standard
evaluation job scores the initial and the optimized prompt on ``dataset`` with the
project's ``criteria`` and writes one Leaderboard row each (D5 default
``compare_with_initial_prompt=True``).

``leaderboard_arn`` omitted means the project's Leaderboard: ``optimize()`` resolves
it from ``DescribeProject`` for ``PromptOptimizer.project_id`` (and refuses an omitted
one without a project). An explicit ``None`` means no Leaderboard ingestion: the eval
jobs run without the ``sagemaker:leaderboard-arn`` tag (a warning).
"""

from __future__ import absolute_import

import re
from typing import Any, Dict, Optional

from .telemetry import emit_on_failure
from ._experimental import SINCE as _SINCE, experimental as _experimental

_ROLE_ARN = re.compile(r"^arn:aws[a-z-]*:iam::\d{12}:role/.+$")
_SAGEMAKER_ARN = re.compile(r"^arn:aws[a-z-]*:sagemaker:[^:]+:\d{12}:.+$")
_HUB_CONTENT_ARN = re.compile(r"^arn:aws[a-z-]*:sagemaker:[^:]+:[^:]*:hub-content/.+$")


class _ProjectLeaderboard:
    """The omitted ``leaderboard_arn``: the project's Leaderboard (resolved at optimize)."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "<project Leaderboard>"

    def __bool__(self):
        return False


PROJECT_LEADERBOARD = _ProjectLeaderboard()


@_experimental(since=_SINCE)
class PromptOptimizationEvalConfig:
    """The held-out evaluation of a run (contract ``PromptOptimizationEvalConfig``)."""

    @emit_on_failure("PromptOptimizationEvalConfig.__init__", rule="evaluation.init")
    def __init__(
        self,
        dataset: Any,
        criteria: str,
        compare_with_initial_prompt: bool = True,
        leaderboard_arn: Any = PROJECT_LEADERBOARD,
        judge_model: Optional[str] = None,
        role: Optional[str] = None,
        mlflow_resource_arn: Optional[str] = None,
        **unknown: Any,
    ):
        from .contract_keys import reject_unknown

        reject_unknown(
            "PromptOptimizationEvalConfig", unknown, PromptOptimizationEvalConfig.__init__
        )
        if dataset is None:
            raise ValueError("[PySDK Error] evaluation dataset is required")
        if not _HUB_CONTENT_ARN.match(str(criteria or "")):
            raise ValueError(
                "[PySDK Error] evaluation criteria must be a hub-content JsonDoc ARN; got %r"
                % (criteria,)
            )
        if not isinstance(compare_with_initial_prompt, bool):
            raise ValueError(
                "[PySDK Error] compare_with_initial_prompt must be a literal bool; got %r"
                % (compare_with_initial_prompt,)
            )
        if (
            leaderboard_arn is not None
            and leaderboard_arn is not PROJECT_LEADERBOARD
            and not _SAGEMAKER_ARN.match(str(leaderboard_arn))
        ):
            raise ValueError(
                "[PySDK Error] leaderboard_arn must be a SageMaker ARN; got %r" % (leaderboard_arn,)
            )
        if role is not None and not _ROLE_ARN.match(str(role)):
            raise ValueError("[PySDK Error] evaluation role must be an IAM role ARN; got %r" % role)
        if mlflow_resource_arn is not None and not _SAGEMAKER_ARN.match(str(mlflow_resource_arn)):
            raise ValueError(
                "[PySDK Error] mlflow_resource_arn must be a SageMaker ARN; got %r"
                % (mlflow_resource_arn,)
            )
        if judge_model is not None and not str(judge_model).strip():
            raise ValueError("[PySDK Error] evaluation judge_model must not be empty")
        self.dataset = dataset
        self.criteria = criteria
        self.compare_with_initial_prompt = compare_with_initial_prompt
        self.leaderboard_arn = leaderboard_arn
        self.judge_model = judge_model
        self.role = role
        self.mlflow_resource_arn = mlflow_resource_arn

    def check_buildable(self) -> None:
        """Refuse what the pipeline cannot run yet (called by ``optimize()``)."""

    @property
    def leaderboard_omitted(self) -> bool:
        """True when ``leaderboard_arn`` was not given (the project's Leaderboard)."""
        return self.leaderboard_arn is PROJECT_LEADERBOARD

    @property
    def eval_keys(self):
        """The prompts that get an eval job: both, or the optimized one alone."""
        return ["initial", "optimized"] if self.compare_with_initial_prompt else ["optimized"]

    def run_fields(
        self, role: Optional[str] = None, leaderboard_arn: Any = PROJECT_LEADERBOARD
    ) -> Dict[str, Any]:
        """The ``RunContext`` eval fields; ``role`` (the optimizer's) is the default.

        ``leaderboard_arn`` is the resolved project Leaderboard, used when this
        config's own was omitted.
        """
        board = leaderboard_arn if self.leaderboard_omitted else self.leaderboard_arn
        if board is PROJECT_LEADERBOARD:
            raise ValueError(
                "[PySDK Error] evaluation.leaderboard_arn was omitted and not resolved "
                "from the project"
            )
        return {
            "evaluation_criteria": self.criteria,
            "eval_role_arn": self.role or role,
            "mlflow_resource_arn": self.mlflow_resource_arn,
            "leaderboard_arn": board,
            "eval_judge_model": self.judge_model,
            "eval_keys": self.eval_keys,
        }

    def __repr__(self):
        """A short description with the criteria and ``compare_with_initial_prompt``."""
        return "PromptOptimizationEvalConfig(criteria=%r, compare_with_initial_prompt=%s)" % (
            self.criteria,
            self.compare_with_initial_prompt,
        )
