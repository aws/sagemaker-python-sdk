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
"""The run's tags: the caller's (S17) and the managed policy's.

Two tag sets, for two kinds of resource:

* :func:`run_tags`: ``sagemaker:project-id`` (when a project is given) plus the
  caller's ``PromptOptimizer(tags=...)``. They go on the SageMaker resources the run
  creates: the pipeline, every step job, the endpoint, its config, model and
  component, the eval jobs and the lineage records.
* :func:`policy_tags`: exactly the tags the ``AmazonSageMakerAIPromptOptimizationAccess``
  managed policy admits on the Bedrock prompts, prompt versions, APO jobs and the
  grader Lambda. Those statements require tags on every create (``Null aws:TagKeys``),
  allow only the ``sagemaker:prompt-optimization-*`` keys and ``sagemaker:project-id``
  (``ForAllValues aws:TagKeys``) and pin the marker
  ``sagemaker:prompt-optimization-managed = true`` on the request and on every later
  write to the resource (``aws:RequestTag`` / ``aws:ResourceTag``). A caller tag on one
  of those resources would be denied, so the caller's tags never go there.

Bedrock and Lambda accept the ``sagemaker:`` key prefix (verified live against both),
so the tags are sent as is, with no fallback: without them the create is denied.
"""

from __future__ import absolute_import

import logging
import re
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)

PROJECT_TAG = "sagemaker:project-id"
SAGEMAKER_PREFIX = "sagemaker:"
# The managed policy's tag namespace on Bedrock and Lambda resources.
POLICY_TAG_PREFIX = "sagemaker:prompt-optimization-"
MANAGED_TAG = POLICY_TAG_PREFIX + "managed"  # the pinned marker, always "true"
RUN_ID_TAG = POLICY_TAG_PREFIX + "run-id"
GRADER_HASH_TAG = POLICY_TAG_PREFIX + "grader-hash"  # on a per-hash grader Lambda
MAX_KEY = 128
MAX_VALUE = 256
MAX_CALLER_TAGS = 40  # AWS allows 50 per resource; the run adds its own markers
# Ownership markers the run sets itself (target_deploy / grader_bridge).
RESERVED_KEYS = (
    "apo-skeleton-owned",  # historical name; resources of earlier runs carry it, keep it
    "apo-run-id",
    "apo-pipeline",
    "apo-keep-endpoint",
    "apo-execution-arn",
    "apo-grader-hash",  # historical name of GRADER_HASH_TAG
    MANAGED_TAG,
    RUN_ID_TAG,
    GRADER_HASH_TAG,
)
_ALLOWED = re.compile(r"^[\w .:/=+\-@]*$", re.UNICODE)

Tag = Dict[str, str]


def check_tags(tags: Optional[List[Any]], project_id: Optional[str] = None) -> List[Tag]:
    """Validate the caller's tags against the AWS tag rules; return a copy.

    Keys 1-128 characters, values 0-256, letters, digits, spaces and ``_ . : / = + - @``;
    no ``aws:`` prefix, no duplicate key, none of the run's own markers, and no
    ``sagemaker:project-id`` (that one comes from ``project_id``).
    """
    if tags is None:
        return []
    if not isinstance(tags, list) or not all(
        isinstance(t, dict) and set(t) == {"Key", "Value"} for t in tags
    ):
        raise ValueError("[PySDK Error] tags must be a list of {'Key', 'Value'} dicts")
    if len(tags) > MAX_CALLER_TAGS:
        raise ValueError(
            "[PySDK Error] at most %d tags (the run adds its own); got %d"
            % (MAX_CALLER_TAGS, len(tags))
        )
    seen = set()
    out: List[Tag] = []
    for tag in tags:
        key, value = tag["Key"], tag["Value"]
        if not isinstance(key, str) or not 1 <= len(key) <= MAX_KEY or not _ALLOWED.match(key):
            raise ValueError(
                "[PySDK Error] tag key %r must be 1-%d characters of letters, digits, spaces "
                "and _ . : / = + - @" % (key, MAX_KEY)
            )
        if not isinstance(value, str) or len(value) > MAX_VALUE or not _ALLOWED.match(value):
            raise ValueError(
                "[PySDK Error] tag value %r (key %s) must be at most %d characters of letters, "
                "digits, spaces and _ . : / = + - @" % (value, key, MAX_VALUE)
            )
        if key.lower().startswith("aws:"):
            raise ValueError("[PySDK Error] tag key %r: the aws: prefix is reserved" % key)
        if key == PROJECT_TAG:
            raise ValueError(
                "[PySDK Error] tag %s comes from project_id; pass project_id=%r instead"
                % (PROJECT_TAG, value)
            )
        if key in RESERVED_KEYS or key.startswith(POLICY_TAG_PREFIX):
            raise ValueError("[PySDK Error] tag key %r is set by the run itself" % key)
        if key in seen:
            raise ValueError("[PySDK Error] tag key %r is given twice" % key)
        seen.add(key)
        out.append({"Key": key, "Value": value})
    return out


def run_tags(ctx) -> List[Tag]:
    """``sagemaker:project-id`` (when known) plus the caller's tags.

    They go on the SageMaker resources the run creates (never on Bedrock or Lambda ones:
    :func:`policy_tags`).
    """
    tags: List[Tag] = []
    project_id = getattr(ctx, "project_id", None)
    if project_id:
        tags.append({"Key": PROJECT_TAG, "Value": str(project_id)})
    for tag in getattr(ctx, "tags", None) or []:
        if tag["Key"] not in {t["Key"] for t in tags}:
            tags.append({"Key": tag["Key"], "Value": tag["Value"]})
    return tags


def policy_tags(ctx) -> List[Tag]:
    """The tags for a Bedrock prompt, prompt version, APO job or grader Lambda.

    They are the managed policy's marker, the run id (when known) and the project id (when known):
    exactly the keys the policy's allowlist admits. The caller's tags are left out.
    """
    tags: List[Tag] = [{"Key": MANAGED_TAG, "Value": "true"}]
    run_id = getattr(ctx, "run_id", None)
    if run_id:
        tags.append({"Key": RUN_ID_TAG, "Value": str(run_id)})
    project_id = getattr(ctx, "project_id", None)
    if project_id:
        tags.append({"Key": PROJECT_TAG, "Value": str(project_id)})
    return tags


def caller_tags(ctx) -> List[Tag]:
    """The caller's ``tags`` alone (no project tag)."""
    return [dict(t) for t in getattr(ctx, "tags", None) or []]


# Leaderboard labels on each held-out eval job. The front door forwards
# ``sagemaker:augmentation-technique`` to the job's leaderboard candidate (an enum,
# PROMPT_OPTIMIZATION so far; unknown values are dropped, so CreateJob never fails on
# it) and ``sagemaker:base-model-id`` fills the candidate's base model, which an
# endpoint ARN alone does not give it.
AUGMENTATION_TECHNIQUE_KEY = "sagemaker:augmentation-technique"
AUGMENTATION_TECHNIQUE = "PROMPT_OPTIMIZATION"
BASE_MODEL_ID_KEY = "sagemaker:base-model-id"


def base_model_id(ctx) -> Optional[str]:
    """The target's base model id for the leaderboard.

    A hub model's id, or a Bedrock model id. ``None`` when the run knows only an endpoint or a model
    package; the caller can pass ``sagemaker:base-model-id`` in ``tags`` then.
    """
    from .target_deploy import is_model_package_arn, parse_hub_model_arn

    model = str(getattr(ctx, "model", None) or "")
    hub = parse_hub_model_arn(model)
    if hub:
        return hub[1]
    if not model or model.startswith("arn:") or is_model_package_arn(model):
        return None
    return model


def base_model_label(base: str, prompt: Optional[str]) -> str:
    """``<base> - <prompt> prompt``: the base-model label of one eval row.

    Both held-out evals test the same endpoint, so the leaderboard gives their rows
    the same name. The base-model label is the one field the caller sets that tells
    them apart (the leaderboard team's suggestion until a caller display name is
    supported). Live on prod, an endpoint candidate keeps this value as sent; a
    Bedrock candidate's label is the model id whatever the tag says. The base is cut
    so the value stays inside the 256-character tag limit.
    """
    if not prompt:
        return base
    suffix = " - %s prompt" % prompt
    return base[: MAX_VALUE - len(suffix)] + suffix


def leaderboard_label_tags(ctx, prompt: Optional[str] = None) -> List[Tag]:
    """The technique and base-model tags of one eval job.

    ``prompt`` (``initial`` / ``optimized``) suffixes the base model, so the two
    rows of a run differ. The caller's own ``sagemaker:base-model-id`` is the base
    when given, and is suffixed the same way; any other key the caller set wins
    and is left out here.
    """
    own = {t["Key"]: t["Value"] for t in caller_tags(ctx)}
    labels = [{"Key": AUGMENTATION_TECHNIQUE_KEY, "Value": AUGMENTATION_TECHNIQUE}]
    model_id = own.get(BASE_MODEL_ID_KEY) or base_model_id(ctx)
    if model_id:
        labels.append({"Key": BASE_MODEL_ID_KEY, "Value": base_model_label(model_id, prompt)})
    return [t for t in labels if t["Key"] == BASE_MODEL_ID_KEY or t["Key"] not in own]


def as_map(tags: List[Tag]) -> Dict[str, str]:
    """Convert ``[{Key, Value}]`` tags to a ``{key: value}`` dict."""
    return {t["Key"]: t["Value"] for t in tags}


def as_bedrock_list(tags: List[Tag]) -> List[Dict[str, str]]:
    """Bedrock's ``[{key, value}]`` form."""
    return [{"key": t["Key"], "value": t["Value"]} for t in tags]
