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
"""``PromptOptimizationTask``: the task in object form (contract).

The starting prompt, the optimization rows and the grader; ``Prepare`` renders them
into APO's single input line. Each ``{{placeholder}}`` names a column of
``dataset``; ``reference_field`` names the gold-answer column.

Datasets (here and on ``PromptOptimizationEvalConfig``) are a ``DataSet`` (its S3
``source`` is read), a hub-content DataSet ARN (resolved to a ``DataSet`` with one
Hub read), an ``s3://`` JSONL URI, a local JSONL path, or a list of row dicts.
"""

from __future__ import absolute_import

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

from .grader import Grader
from .prompt_template import PromptTemplate
from .telemetry import emit_on_failure
from ._experimental import SINCE as _SINCE, experimental as _experimental

Row = Dict[str, Any]


@dataclass
class DatasetRef:
    """A dataset resolved to what ``PreSplitDatasetSource`` reads, plus its handle."""

    ref: Union[str, List[Row]]  # s3:// URI, local path, or inline rows
    version: Optional[str] = None  # DataSet ARN when the dataset came from the registry


def _arn_name(arn: str) -> str:
    parts = arn.split("/")
    return parts[3] if ":hub-content/" in arn and len(parts) >= 4 else parts[-1]


def _arn_version(arn: str) -> Optional[str]:
    parts = arn.split("/")
    return parts[4] if ":hub-content/" in arn and len(parts) >= 5 else None


def default_dataset_resolver(arn: str) -> Any:
    """Load a registered DataSet by hub-content ARN (one Hub read, at ``optimize()``)."""
    from sagemaker.ai_registry.dataset import DataSet

    return DataSet.get(_arn_name(arn), hub_name=arn.split("/")[1], version=_arn_version(arn))


def resolve_dataset(
    dataset: Any, resolver: Optional[Callable[[str], Any]] = None, label: str = "dataset"
) -> DatasetRef:
    """Resolve a contract dataset value to a :class:`DatasetRef`."""
    if isinstance(dataset, list):
        if not all(isinstance(row, dict) for row in dataset):
            raise ValueError("[PySDK Error] %s rows must be dicts" % label)
        return DatasetRef(list(dataset))
    if isinstance(dataset, str):
        text = dataset.strip()
        if text.startswith("arn:"):
            if ":hub-content/" not in text:
                raise ValueError(
                    "[PySDK Error] %s must be a DataSet hub-content ARN; got %r" % (label, text)
                )
            return resolve_dataset((resolver or default_dataset_resolver)(text), label=label)
        if not text:
            raise ValueError("[PySDK Error] %s must not be empty" % label)
        return DatasetRef(text)
    source = getattr(dataset, "source", None)
    if isinstance(source, str) and source:
        return DatasetRef(source, version=getattr(dataset, "arn", None))
    raise ValueError(
        "[PySDK Error] %s must be a DataSet, a DataSet ARN, an s3:// URI, a JSONL path or a "
        "list of rows; got %r" % (label, type(dataset).__name__)
    )


def read_rows(
    ref: DatasetRef, s3_reader: Optional[Callable[[str], str]] = None
) -> Optional[List[Row]]:
    """The rows behind ``ref`` when readable from the caller, else ``None``.

    Inline rows and local files are always readable; an ``s3://`` URI only with an
    ``s3_reader`` (``uri -> text``).
    """
    if isinstance(ref.ref, list):
        return ref.ref
    if ref.ref.startswith("s3://"):
        if s3_reader is None:
            return None
        text = s3_reader(ref.ref)
    else:
        try:
            with open(ref.ref) as handle:
                text = handle.read()
        except OSError:
            return None
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@_experimental(since=_SINCE)
class PromptOptimizationTask:
    """The starting prompt, the optimization rows and the grader."""

    @emit_on_failure("PromptOptimizationTask.__init__", rule="task.init")
    def __init__(
        self,
        prompt: Union[str, PromptTemplate],
        dataset: Any,
        reference_field: str = "response",
        grader: Optional[Grader] = None,
        dataset_arn: Optional[str] = None,
        **unknown: Any,
    ):
        """``dataset_arn``: the registered DataSet version that ``dataset`` was read from.

        Applies when ``dataset`` is inline rows, a path or an S3 URI. Lineage only: the rows sent
        are still ``dataset``; the run's lineage links this DataSet to the APO job. Ignored when
        ``dataset`` is itself a DataSet or DataSet ARN.
        """
        from .contract_keys import reject_unknown

        reject_unknown("PromptOptimizationTask", unknown, PromptOptimizationTask.__init__)
        if isinstance(prompt, str):
            if not prompt.strip():
                raise ValueError("[PySDK Error] task prompt must not be empty")
            prompt = PromptTemplate(prompt)
        if not isinstance(prompt, PromptTemplate):
            raise ValueError(
                "[PySDK Error] task prompt must be a PromptTemplate or a string; got %r"
                % type(prompt).__name__
            )
        if not prompt.variables:
            raise ValueError(
                "[PySDK Error] task prompt needs at least one {{placeholder}} naming a dataset "
                "column"
            )
        if dataset is None:
            raise ValueError("[PySDK Error] task dataset is required")
        if not isinstance(reference_field, str) or not reference_field.strip():
            raise ValueError("[PySDK Error] reference_field must be a column name")
        if reference_field in prompt.variables:
            raise ValueError(
                "[PySDK Error] reference_field %r is also a prompt placeholder" % reference_field
            )
        if grader is not None and not isinstance(grader, Grader):
            raise ValueError(
                "[PySDK Error] task grader must be a Grader; got %r" % type(grader).__name__
            )
        if dataset_arn is not None and (
            not isinstance(dataset_arn, str) or ":hub-content/" not in dataset_arn
        ):
            raise ValueError(
                "[PySDK Error] dataset_arn must be a DataSet hub-content ARN; got %r"
                % (dataset_arn,)
            )
        self.prompt = prompt
        self.dataset = dataset
        self.reference_field = reference_field
        self.grader = grader
        self.dataset_arn = dataset_arn

    @property
    def placeholders(self) -> List[str]:
        """The placeholder variables of the prompt."""
        return list(self.prompt.variables)

    @property
    def prompt_variable(self) -> str:
        """The ``RunContext.prompt_variable`` that binds each placeholder to its column.

        ``rows_to_apo_samples`` binds a multi-variable template by column name, but a
        single-variable one to ``prompt_variable``; naming the placeholder itself makes
        ``{{ticket}}`` read ``row["ticket"]`` (the contract), not ``row["query"]``.
        """
        return self.placeholders[0] if len(self.placeholders) == 1 else "query"

    def __repr__(self):
        """A short description with the placeholders, reference field and grader."""
        return "PromptOptimizationTask(placeholders=%s, reference_field=%r, grader=%r)" % (
            self.placeholders,
            self.reference_field,
            self.grader,
        )
