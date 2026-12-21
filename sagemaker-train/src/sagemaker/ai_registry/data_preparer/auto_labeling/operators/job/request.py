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
"""The labeling job request: the task contract, the client-side checks, and the typed config.

A SyntheticDataGeneration job runs in labeling mode when its request carries a
``labeling.<task>`` ``DatasetOptions.Type``; ``DatasetOptions.Config`` carries the
task's options and the service supplies the labeling program. One ``CreateJob`` then
labels, votes, scores, calibrates, routes and registers; the client reads the result
back through the Hub entry.

:func:`build_labeling_request` builds that request document from plain arguments and
checks, before anything is uploaded or spent, the rules a client can check (the ones the
service also refuses at ``CreateJob``: text fields, the input channel, the panel size
for the task and routing, evaluation data, the target range). It is pure.
:func:`to_dataset_job_config` turns the document into a
:class:`~sagemaker.ai_registry.data_preparer.configs.DatasetJobConfig` carrying the typed
``*LabelingOptions`` shapes, so the request the SDK sends is the typed one.

The contract tables (``PREDICTION_FIELDS``, ``GOLD_FIELDS``, the vote and resample tasks,
the fixed service limits) and :func:`spec_score_scale` (how the job reads a spec's score
scale) live here too.
"""

from __future__ import absolute_import

import json
import math
import re
from typing import Any, Dict

from pydantic import ValidationError

from sagemaker.core.experimental import experimental_parameter
from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.configs import DatasetJobConfig
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling.operators._fields import (
    reserved_field_reason,
    reserved_text_field_conflicts,
)


class LabelingRequestError(DataPreparerOperatorError):
    """A labeling request the service would reject, caught before anything is spent.

    The message names the request field.
    """


# The CreateJob schema version that carries DatasetOptions. A current SDK resolves
# SyntheticDataGeneration to 2.0.0 on its own (its ceiling is 2); the pin is kept so
# older SDKs (ceiling 1) still send v2, not a v1 request that rejects every labeling
# field.
LABELING_SCHEMA_VERSION = "2.0.0"
TYPE_PREFIX = "labeling."
# task -> the field the service-owned program writes its prediction to
PREDICTION_FIELDS = {
    "classification": "label",
    "ner": "entities",
    "qa": "answer",
    "ordinal": "score",
    "llm_judge": "judge_score",
    "summarization": "summary",
    "detection": "objects",
}
LABELING_TASKS = tuple(PREDICTION_FIELDS)
# task -> the gold field the skill's seeds carry (input-output-contract.md, Inputs)
GOLD_FIELDS = {
    "classification": "gt_label",
    "ner": "gt_entities",
    "qa": "gt_answers",
    "ordinal": "gt_score",
    "llm_judge": "gt_score",
    "summarization": "gt_summary",
    "detection": "gt_objects",
}
# Confidence mechanism per task (design section 4): a vote across the jury, or one
# model resampled; summarization has neither and is graded by Scoring.Graders.
VOTE_TASKS = frozenset({"classification", "ner", "qa", "detection"})
# The tasks whose input is an image (Config.ImageField); detection requires it.
IMAGE_TASKS = frozenset({"classification", "detection"})
RESAMPLE_TASKS = frozenset({"ordinal", "llm_judge"})
CERTIFIABLE_TASKS = VOTE_TASKS
NO_PROMISE_TASKS = ("ordinal", "llm_judge", "summarization")

# The labeling program's score-scale reader (the scale a resample band and the
# llm_judge tolerance are sized from): a range under a `Scale` heading, a "scale of X
# to Y" / "Scale: X to Y" / "X to Y scale" phrase, or "from X to Y" / "between X and
# Y" in a sentence about a score or rating.
_SCALE_NUMBER = r"(-?\d+(?:\.\d+)?)"
_SCALE_RANGE = _SCALE_NUMBER + r"\s*(?:to|-|\u2013|\u2014)\s*" + _SCALE_NUMBER
_SCALE_KEYWORD = r"(?i)\b(?:score|scores|scored|rate|rated|rating|grade)\b[^.\n]{0,80}?"


def spec_score_scale(spec_text):
    """The ``[low, high]`` score scale a spec states, read the way the labeling job reads it.

    A range under a ``Scale`` heading, a "scale of X to Y" / "Scale: X to Y" / "X to Y
    scale" phrase, or "from X to Y" / "between X and Y" in a sentence about a score or
    rating. ``None`` when the spec states none; a corpus run of ordinal / llm_judge with
    none fails at load.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import spec_score_scale

        scale = spec_score_scale(spec_text)  # [1, 5], read the way the labeling job reads it
    """
    spec = spec_text or ""
    block = re.search(
        r"(?im)^#+\s*(?:score\s+|rating\s+)?scale\b(.*?)(?=^#+\s|\Z)", spec, re.DOTALL
    )
    patterns = [
        (block.group(1) if block else "", _SCALE_RANGE),
        (spec, r"(?i)\bscale\s*:?\s*(?:of\s+|from\s+)?" + _SCALE_RANGE),
        (spec, r"(?i)" + _SCALE_RANGE + r"\s+(?:point\s+)?scale\b"),
        (spec, _SCALE_KEYWORD + r"\bfrom\s+" + _SCALE_NUMBER + r"\s+to\s+" + _SCALE_NUMBER),
        (spec, _SCALE_KEYWORD + r"\bbetween\s+" + _SCALE_NUMBER + r"\s+and\s+" + _SCALE_NUMBER),
    ]
    for text, pattern in patterns:
        m = re.search(pattern, text)
        if m and float(m.group(1)) < float(m.group(2)):
            return [float(m.group(1)), float(m.group(2))]
    return None


# Fixed service rules (the control plane's labeling validation and the labeling
# program's configuration). Not knobs: a request outside them is rejected.
MIN_TARGET = 0.85  # the spot-check's 7-error withdraw rule is defined for 0.85/0.90/0.95
MAX_TARGET = 0.99
MIN_JURORS = 2  # a vote needs a panel
MAX_JURORS = 5  # ModelConfig.SampleGenerationModelConfigs maxItems
MAX_LABELING_ROWS = 50_000  # enforced by the container at load; stated to the user
MAX_SPEC_BYTES = 64 * 1024
MAX_DEMOS = 100
MAX_DEMOS_BYTES = 64 * 1024
MIN_EVAL_ROWS = 50  # rule 7: fewer eval rows cannot certify
WARN_EVAL_ROWS = 100  # rule 7: under 100 at a target >= 0.95 the bound is wide
WARN_TARGET = 0.95
MIN_AGREEMENT = 0.75  # finalizer constant, reported as MinAgreement
BAR_CUTOFF = 0.85  # the cutoff of a job with no gold or no target
SPOT_CHECK_WITHDRAW_AT = 7
# spot-check size at the three targets the withdraw rule is defined for: the smallest
# zero-error Clopper-Pearson draw (the container's finalizer.spot_check_size). Only the
# no-seed message prints these; the job reports the size it drew as SpotCheckRows.
SPOT_CHECK_ROWS = {0.85: 19, 0.90: 29, 0.95: 59}

# Opt-in options. Each is sent only when its argument is given; absent, the job runs
# as it does without them. The tasks that take each option are one set apiece.
CONFIDENCE_METHODS = ("agreement", "stated", "verbalized")
# Confidence.Method verbalized (opt-in, off by default): one model states a 0 to 1
# confidence_score with its label and the job routes on it (the 0.75 floor stays on unless
# Confidence.FloorBypass). A corpus
# run (Routing) labels with exactly one model: there is no jury and no vote.
VERBALIZED = "verbalized"
# The container's opt-in options, passed through (the service checks the combinations at submit):
# Confidence.Estimator judge / panel with Confidence.Models, Confidence.Recalibration platt, and
# Config.Optimizer (an object, Mode protegi). Each is sent only when its argument is given.
CONFIDENCE_ESTIMATORS = ("judge", "panel")
RECALIBRATIONS = ("platt",)

DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9](-*[A-Za-z0-9])*$")
DATASET_NAME_MAX = 63
# InputDatasetArn / EvaluationData.DatasetArn: a DataSet ARN. The control plane
# requires the version, so the version group is not optional here.
DATASET_ARN_RE = re.compile(
    r"^arn:[a-z0-9-.]{1,63}:sagemaker:[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+:[0-9]{12}:hub-content/"
    r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}/DataSet/[a-zA-Z0-9](-*[a-zA-Z0-9]){0,63}"
    r"/[0-9]{1,4}(\.[0-9]{1,4}){0,2}$"
)
S3_URI_RE = re.compile(r"^s3://([^/]+)/(.+)$")
# A model id under a cross-region inference profile (us., eu., apac., global., jp., ...) is the
# same model as the bare id: the container's duplicate-grader check canonicalizes this
# way, so the skill does too.
_INFERENCE_PROFILE_PREFIX = re.compile(r"^(us|eu|apac|global|jp|au|ca|sa|us-gov)\.")

# The job folder's layout (container contract) and the index keys the finalizer writes.
OUTPUT_SUBDIR = "output"
REVIEW_SUBDIR = "review"
LABELING_SUBDIR = "labeling"
INDEX_FILENAME = "index.json"
SUMMARY_FILENAME = "labeling_summary.json"
LABELS_FILENAME = "labels.jsonl"
FAILURES_FILENAME = "failures.jsonl"
HELD_OUT_FILENAME = "held_out_report.json"
REVIEW_FILENAME = "review_rows.jsonl"
REVIEW_MODEL_OUTPUT_FILENAME = "review_rows.model_output.jsonl"
SPEC_FILENAME = "spec.md"
REPORT_HTML_FILENAME = "report.html"
# The job's Bedrock token usage, at the job output root (beside report.json, one level above
# labeling/index.json); not an index artifact, so its URI is derived from the index's.
TOKEN_USAGE_FILENAME = "token_usage_report.json"
# index.json "Artifacts" key -> the local file name the skill keeps it under
INDEX_ARTIFACTS = {
    "LabelingSummary": SUMMARY_FILENAME,
    "Labels": LABELS_FILENAME,
    "ReviewRows": REVIEW_FILENAME,
    "ReviewModelOutput": REVIEW_MODEL_OUTPUT_FILENAME,
    "Failures": FAILURES_FILENAME,
    "HeldOutReport": HELD_OUT_FILENAME,
    "Report": REPORT_HTML_FILENAME,
    "Spec": SPEC_FILENAME,
    "OptimizerResult": "optimizer_result.json",  # only a Config.Optimizer job lists it
}


def labeling_type(task):
    """`labeling.<task>` for a task of LABELING_TASKS, else LabelingRequestError."""
    if task not in PREDICTION_FIELDS:
        raise LabelingRequestError(
            f"task {task!r} is not a labeling task; one of {', '.join(LABELING_TASKS)}"
        )
    return TYPE_PREFIX + task


def task_of_type(type_value):
    """The task of a `labeling.<task>` value, or None."""
    if isinstance(type_value, str) and type_value.startswith(TYPE_PREFIX):
        task = type_value[len(TYPE_PREFIX) :]
        return task if task in PREDICTION_FIELDS else None
    return None


def bar_vote_note(n_jurors, cutoff=BAR_CUTOFF):
    """What the fixed bar a no-target run accepts at means on an ``n_jurors`` panel.

    The job's vote confidence is the agreeing jurors over the panel size, so a row clears
    the bar only with ``ceil(cutoff * n)`` votes: 3 of 3, but 4 of 4 and 5 of 5. Above 3
    jurors that is every juror, and the bar tightens as the panel grows.

    Returns:
        The note, or ``None`` when the bar is not stricter than a person would expect.
    """
    if not isinstance(n_jurors, int) or n_jurors <= 3:
        return None
    need = math.ceil(cutoff * n_jurors - 1e-9)
    if need < n_jurors:
        return None
    return (
        f"with no --target the job accepts a row at the fixed {cutoff} bar, which on "
        f"{n_jurors} jurors means all {n_jurors} agree ({need} of {n_jurors}; "
        f"{n_jurors - 1} of {n_jurors} is {round((n_jurors - 1) / n_jurors, 4)}). "
        "Every juror agreeing is rarer on a bigger panel, so more rows go to review "
        "than on 3 jurors. Use 3 jurors, or give the run gold and a --target so the "
        "job fits the cutoff to the panel."
    )


def canonical_model_id(model_id):
    """A model id without its cross-region inference-profile prefix."""
    return _INFERENCE_PROFILE_PREFIX.sub("", model_id or "")


def validate_dataset_name(name, field="DatasetName"):
    """``name`` as a Hub DataSet name, else :class:`LabelingRequestError` naming ``field``.

    1 to 63 letters, digits and hyphens, starting and ending with a letter or digit.
    """
    if not isinstance(name, str) or not name:
        raise LabelingRequestError(f"{field} is required")
    if len(name) > DATASET_NAME_MAX or not DATASET_NAME_RE.fullmatch(name):
        raise LabelingRequestError(
            f"{field} {name!r} must be 1 to {DATASET_NAME_MAX} letters, digits and hyphens, "
            "starting and ending with a letter or digit (no underscores, dots or spaces)"
        )
    return name


def scratch_dataset_name(dataset_name, stage, run_id):
    """The run-unique name a working job registers under: ``<dataset_name>-<stage>-<run id>``.

    A reused name appends a version to an existing entry instead of failing, so every
    round gets its own. The stage and run id are kept whole and the dataset name is
    trimmed to fit ``DATASET_NAME_MAX``.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import scratch_dataset_name

        scratch_dataset_name("tickets", "dev", "r01")  # 'tickets-dev-r01'

    Raises:
        LabelingRequestError: No stage, a run id with no letter or digit, or no room left
            for the name.
    """
    stage_slug = re.sub(r"[^A-Za-z0-9]+", "-", stage or "").strip("-").lower()
    run_slug = re.sub(r"[^A-Za-z0-9]+", "-", run_id or "").strip("-")
    if not stage_slug:
        raise LabelingRequestError("--stage is required for a scratch job (e.g. dev, val)")
    if not run_slug:
        raise LabelingRequestError("--run-id must contain a letter or digit")
    suffix = f"-{stage_slug}-{run_slug}"
    room = DATASET_NAME_MAX - len(suffix)
    if room < 1:
        raise LabelingRequestError(
            f"--stage {stage!r} and --run-id {run_id!r} leave no room for the dataset "
            f"name in a {DATASET_NAME_MAX}-character Hub name; use a shorter run id"
        )
    base = re.sub(r"[^A-Za-z0-9-]+", "-", dataset_name or "autolabel")[:room].strip("-")
    return validate_dataset_name(
        (base or "autolabel")[:room].rstrip("-") + suffix, "the scratch DatasetName"
    )


def _check_s3_uri(value, field):
    if not isinstance(value, str) or not S3_URI_RE.match(value):
        raise LabelingRequestError(f"{field} must be an s3://bucket/key URI, got {value!r}")
    return value


_KMS_KEY_RE = re.compile(r"^[-/:_a-zA-Z0-9]{1,2048}$")  # the service schema's KmsKeyId pattern
_VPC_ID_RE = re.compile(r"^[-0-9a-zA-Z]{1,32}$")


def _check_kms_key_id(value):
    if not isinstance(value, str) or not _KMS_KEY_RE.match(value):
        raise LabelingRequestError(
            f"OutputDataConfig.KmsKeyId must be a KMS key id, ARN or alias, got {value!r}"
        )
    return value


def _check_vpc_config(value):
    """The ``VpcConfig`` object, checked against the service schema's limits."""
    limits = {"Subnets": 16, "SecurityGroupIds": 5}
    if not isinstance(value, dict) or set(value) != set(limits):
        raise LabelingRequestError("VpcConfig needs exactly the keys Subnets and SecurityGroupIds")
    for key, most in limits.items():
        ids = value[key]
        if (
            not isinstance(ids, (list, tuple))
            or not 1 <= len(ids) <= most
            or not all(isinstance(i, str) and _VPC_ID_RE.match(i) for i in ids)
        ):
            raise LabelingRequestError(
                f"VpcConfig.{key} must list 1 to {most} ids of letters, digits and dashes"
            )
    return {key: list(value[key]) for key in limits}


def _check_dataset_arn(value, field):
    if not isinstance(value, str) or not DATASET_ARN_RE.match(value):
        raise LabelingRequestError(
            f"{field} must be a versioned Hub DataSet ARN "
            "(arn:aws:sagemaker:<region>:<account>:hub-content/<hub>/DataSet/<name>/<version>), "
            f"got {value!r}"
        )
    return value


def _model_config(model_id):
    # ModelId only: CreateJob refuses TargetTokensPerMinute on every model config.
    return {"ModelId": model_id}


_GRADER_TPM_REFUSED = (
    "Scoring.Graders[] takes ModelId and ReasoningEffort; the service refuses "
    "TargetTokensPerMinute on a grader"
)


def _graders_config(graders):
    """``Scoring.Graders`` in the request shape, passed through.

    Model ids or ``{ModelId, ReasoningEffort?}`` dicts. The service checks the count,
    the task, the reasoning effort and that no grader is the labeling model, and refuses
    at ``CreateJob`` before any job starts. It also refuses ``TargetTokensPerMinute`` on a
    grader, so that key is refused here before anything is sent.
    """
    for g in graders:
        if isinstance(g, dict) and "TargetTokensPerMinute" in g:
            raise LabelingRequestError(_GRADER_TPM_REFUSED)
    return [{"ModelId": g} if isinstance(g, str) else dict(g or {}) for g in graders] or None


def _image_config(  # pylint: disable=too-many-arguments
    *, task, image_field, image_s3_prefix, match_iou, confidence_method, confidence_estimator
):
    """``{"ImageField": {...}[, "Detection": {...}]}`` for an image request; ``{}`` for text.

    The rules are those of :class:`~.shapes.ImageField` and :class:`~.shapes.Detection`,
    raised here as :class:`LabelingRequestError` naming the request field.
    """
    residency = None
    if isinstance(image_field, (dict, S.ImageField)):
        if image_s3_prefix is not None:
            raise LabelingRequestError(
                "ImageField: pass the S3 prefix in the image_field object or as "
                "image_s3_prefix, not both"
            )
        given = _object_config(image_field, "ImageField")
        image_field, image_s3_prefix = given.get("Field"), given.get("S3Prefix")
        residency = given.get("Residency")
        unknown = sorted(set(given) - {"Field", "S3Prefix", "Residency"})
        if unknown:
            raise LabelingRequestError(f"ImageField has unknown keys {unknown}")
    if not (image_field or image_s3_prefix or match_iou is not None or task == "detection"):
        return {}
    if task not in IMAGE_TASKS:
        raise LabelingRequestError(
            f"ImageField and Detection are supported for {', '.join(sorted(IMAGE_TASKS))} only, "
            f"not labeling.{task}"
        )
    if not image_field:
        raise LabelingRequestError(
            "labeling.detection needs ImageField: its input is the image"
            if task == "detection"
            else "Detection and ImageField options need ImageField (image_field, image_s3_prefix)"
        )
    try:
        S.ImageField(field=image_field, s3_prefix=image_s3_prefix or "")
    except ValueError as e:
        msg = e.errors()[0]["msg"] if hasattr(e, "errors") else str(e)
        raise LabelingRequestError(msg.removeprefix("Value error, ")) from None
    out = {"ImageField": {"Field": image_field, "S3Prefix": image_s3_prefix}}
    if residency is not None:
        out["ImageField"]["Residency"] = residency  # the typed options check its value
    if match_iou is not None:
        if task != "detection":
            raise LabelingRequestError(
                "Detection.MatchIoU is supported for labeling.detection only"
            )
        if (
            isinstance(match_iou, bool)
            or not isinstance(match_iou, (int, float))
            or not S.MIN_MATCH_IOU <= match_iou <= S.MAX_MATCH_IOU
        ):
            raise LabelingRequestError(
                f"Detection.MatchIoU must be a number from {S.MIN_MATCH_IOU} to "
                f"{S.MAX_MATCH_IOU}, got {match_iou!r}"
            )
        out["Detection"] = {"MatchIoU": float(match_iou)}
    if task == "detection" and (
        confidence_method not in (None,) + S.BOX_CONFIDENCE_METHODS or confidence_estimator
    ):
        raise LabelingRequestError(
            "labeling.detection takes only Confidence.Method stated: one model states a "
            "confidence for each box"
        )
    if confidence_estimator:
        raise LabelingRequestError(
            "Confidence.Estimator cannot be combined with Config.ImageField: its calls do "
            "not carry the image"
        )
    return out


def _image_features_config(  # pylint: disable=too-many-arguments
    *,
    image_quality,
    image_demos_per_class,
    image_embedding_model,
    trained_vote,
    group_field,
    image_shift_check=None,
    image_embedding=None,
):
    """The image keys of ``Config`` from plain values; ``{}`` when none is set.

    The keys are ``ImageQuality``, ``ImageEmbedding``, ``TrainedVote`` and the
    ``ImageRetrieval`` demos source.

    Only the value shapes are checked here; the combination rules are those of the typed
    options (:func:`_check_typed_options` runs them on the built document).
    """
    out = {}
    if image_quality is not None:
        if image_quality not in S.IMAGE_QUALITY_GATES:
            raise LabelingRequestError(
                f"ImageQuality.Gate must be one of {', '.join(S.IMAGE_QUALITY_GATES)}, "
                f"got {image_quality!r}"
            )
        out["ImageQuality"] = {"Gate": image_quality}
    if image_demos_per_class == "auto":
        out["Demos"] = {"ImageRetrieval": {}}  # the job picks PerClass
    elif image_demos_per_class is not None:
        if (
            isinstance(image_demos_per_class, bool)
            or not isinstance(image_demos_per_class, int)
            or not S.MIN_RETRIEVAL_PER_CLASS <= image_demos_per_class <= S.MAX_RETRIEVAL_PER_CLASS
        ):
            raise LabelingRequestError(
                f'Demos.ImageRetrieval.PerClass must be "auto" or an integer from '
                f"{S.MIN_RETRIEVAL_PER_CLASS} to {S.MAX_RETRIEVAL_PER_CLASS}, got "
                f"{image_demos_per_class!r}"
            )
        out["Demos"] = {"ImageRetrieval": {"PerClass": image_demos_per_class}}
    embedding = {}
    for key, value in (("ModelId", image_embedding_model), ("GroupField", group_field)):
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise LabelingRequestError(
                f"ImageEmbedding.{key} must be a non-blank string with no leading or "
                "trailing space"
            )
        embedding[key] = value
    if image_shift_check is not None:
        if image_shift_check not in S.IMAGE_SHIFT_CHECK_MODES:
            raise LabelingRequestError(
                f"ImageEmbedding.ShiftCheck must be one of {', '.join(S.IMAGE_SHIFT_CHECK_MODES)}, "
                f"got {image_shift_check!r}"
            )
        embedding["ShiftCheck"] = image_shift_check
    if image_embedding is not None:
        given = _object_config(image_embedding, "ImageEmbedding")
        twice = sorted(set(given) & set(embedding))
        if twice:
            raise LabelingRequestError(
                f"ImageEmbedding.{twice[0]} is given both in image_embedding and as its own "
                "argument; pass it once"
            )
        embedding.update(given)  # the typed options check the keys and values
    if embedding:
        out["ImageEmbedding"] = embedding
    if trained_vote is not None:
        out["TrainedVote"] = _trained_vote_config(trained_vote)
    return out


def _scoring_config(scoring, target):
    """``(target, other Scoring keys)`` from a ``scoring`` object and the ``target`` argument."""
    if scoring is None:
        return target, {}
    extra = _object_config(scoring, "Scoring")
    if "Graders" in extra:
        raise LabelingRequestError("Scoring.Graders comes from graders, not the scoring object")
    given = extra.pop("Target", None)
    if given is not None:
        if target is not None and target != given:
            raise LabelingRequestError(
                f"Scoring.Target is given twice, {target!r} as target and {given!r} in scoring; "
                "pass one"
            )
        target = given
    return target, extra


def _ner_config(ner):
    """``Config.Ner`` from an object or its JSON text, as given; the typed options check it."""
    if isinstance(ner, S.Ner):
        return ner.model_dump(by_alias=True, exclude_none=True)
    if isinstance(ner, str):
        try:
            ner = json.loads(ner)
        except ValueError as e:
            raise LabelingRequestError(f"Ner is not valid JSON: {e}") from None
    if not isinstance(ner, dict):
        raise LabelingRequestError("Ner is an object of Offsets, AllowOverlap and MultiType")
    unknown = sorted(set(ner) - set(S.NER_KEYS))
    if unknown:
        raise LabelingRequestError(
            f"Ner has unknown keys {unknown}; expected some of {list(S.NER_KEYS)}"
        )
    nulls = sorted(k for k, v in ner.items() if v is None)
    if nulls:
        # The service refuses an explicit null; omit a switch to take its default.
        raise LabelingRequestError(f"Ner.{nulls[0]} must be true or false; omit it for the default")
    return dict(ner)


def _object_config(value, name):
    """A Config object from a dict, a pydantic model or its JSON text; the typed options check its keys."""
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True, exclude_none=True)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as e:
            raise LabelingRequestError(f"{name} is not valid JSON: {e}") from None
    if not isinstance(value, dict):
        raise LabelingRequestError(f"{name} is an object")
    return dict(value)


def _masks_config(masks):
    """``Config.Masks`` from an object, an ``S.Masks`` or its JSON text; the typed options check it."""
    if isinstance(masks, S.Masks):
        return masks.model_dump(by_alias=True, exclude_none=True)
    if isinstance(masks, str):
        try:
            masks = json.loads(masks)
        except ValueError as e:
            raise LabelingRequestError(f"Masks is not valid JSON: {e}") from None
    if not isinstance(masks, dict) or not {"Field", "Format"} <= set(masks):
        raise LabelingRequestError("Masks is an object with at least Field and Format")
    unknown = sorted(set(masks) - set(S.MASKS_KEYS))
    if unknown:
        raise LabelingRequestError(
            f"Masks has unknown keys {unknown}; expected some of {list(S.MASKS_KEYS)}"
        )
    return dict(masks)


def _trained_vote_config(trained_vote):
    """``Config.TrainedVote`` from a role name or a ``{Role?, MinGoldRows?, JuryOn?}`` object.

    Role and MinGoldRows are always written (the defaults when unset), so the request says
    what ran. JuryOn is opt-in: written only when given. An ``S.TrainedVote`` is read as
    its object.
    """
    if isinstance(trained_vote, S.TrainedVote):
        trained_vote = trained_vote.model_dump(by_alias=True, exclude_none=True)
    if isinstance(trained_vote, str):
        trained_vote = {"Role": trained_vote}
    if not isinstance(trained_vote, dict) or set(trained_vote) - {"Role", "MinGoldRows", "JuryOn"}:
        raise LabelingRequestError(
            "TrainedVote is a role name (cascade, agree or classifier) or an object with "
            "Role, MinGoldRows and JuryOn"
        )
    role = trained_vote.get("Role", S.DEFAULT_TRAINED_VOTE_ROLE)
    rows = trained_vote.get("MinGoldRows", S.DEFAULT_TRAINED_VOTE_GOLD_ROWS)
    if role not in S.TRAINED_VOTE_ROLES:
        raise LabelingRequestError(
            f"TrainedVote.Role must be one of {', '.join(S.TRAINED_VOTE_ROLES)}, got {role!r}"
        )
    if (
        isinstance(rows, bool)
        or not isinstance(rows, int)
        or not S.MIN_TRAINED_VOTE_GOLD_ROWS <= rows <= S.MAX_TRAINED_VOTE_GOLD_ROWS
    ):
        raise LabelingRequestError(
            f"TrainedVote.MinGoldRows must be an integer from {S.MIN_TRAINED_VOTE_GOLD_ROWS} "
            f"to {S.MAX_TRAINED_VOTE_GOLD_ROWS}, got {rows!r}"
        )
    out = {"Role": role, "MinGoldRows": rows}
    if "JuryOn" in trained_vote:
        jury_on = trained_vote["JuryOn"]
        if jury_on not in S.TRAINED_VOTE_JURY_ON:
            raise LabelingRequestError(
                f"TrainedVote.JuryOn must be one of {', '.join(S.TRAINED_VOTE_JURY_ON)}, got {jury_on!r}"
            )
        if jury_on == "uncertain" and role == "classifier":
            raise LabelingRequestError(
                'TrainedVote.JuryOn "uncertain" needs Role cascade or agree; Role classifier asks no jury'
            )
        out["JuryOn"] = jury_on
    return out


def build_labeling_request(  # pylint: disable=too-many-statements,too-many-locals,too-many-branches
    *,
    task,
    text_fields,
    spec_s3_uri,
    model_ids,
    dataset_name,
    output_s3_uri,
    input_s3_uri=None,
    input_dataset_arn=None,
    demos_s3_uri=None,
    eval_s3_uri=None,
    eval_dataset_arn=None,
    label_field=None,
    target=None,
    review_dataset_name=None,
    graders=None,
    hub_name=None,
    kms_key_id=None,
    vpc_config=None,
    review_split=None,
    human_verify=None,
    review_contradicted_labels=None,
    split_template=None,
    source_agreement=None,
    confirm_order=None,
    confidence_method=None,
    confidence_estimator=None,
    judge_models=None,
    confidence_recalibration=None,
    optimizer=None,
    confidence_floor_bypass=False,
    image_field=None,
    image_s3_prefix=None,
    match_iou=None,
    image_quality=None,
    image_demos_per_class=None,
    image_embedding_model=None,
    trained_vote=None,
    group_field=None,
    image_shift_check=None,
    masks=None,
    ner=None,
    image_embedding=None,
    scoring=None,
    output_field_name: str = "OutputS3Uri",
):
    """The labeling ``CreateJob`` document, checked before anything is uploaded or spent.

    Use it to build every labeling request, a refine round or the corpus run, from plain
    values; hand the result to :func:`to_dataset_job_config` to submit it. The checks here
    are the rules a client can check (the service refuses the same things at ``CreateJob``,
    and the option combinations are the service's alone), so a wrong request fails here
    with the field named instead of after an upload. Pure: no I/O.

    Args:
        task: ``classification``, ``ner``, ``qa``, ``ordinal``, ``llm_judge`` or
            ``summarization``.
        text_fields: The input fields to label from, in order; no name the output or the
            review file reserves.
        spec_s3_uri: The labeling spec's ``s3://`` URI (at most 64 KiB).
        model_ids: The panel: the jury of a corpus run (``review_dataset_name`` set; 2 to
            5 models on a vote task, exactly 1 on ordinal / llm_judge), or the one model
            of a refine round.
        dataset_name: The labeled DataSet's name.
        output_s3_uri: Where the job writes.
        input_s3_uri: The rows to label, as an S3 URI (one of this and
            ``input_dataset_arn``).
        input_dataset_arn: The rows to label, as a versioned DataSet ARN.
        demos_s3_uri: Labeled examples (at most 100 rows, 64 KiB).
        eval_s3_uri: Gold rows, as an S3 URI (one of this and ``eval_dataset_arn``).
        eval_dataset_arn: Gold rows, as a DataSet ARN.
        label_field: The gold field; required with evaluation data, never a text field.
        target: ``Scoring.Target`` in ``[MIN_TARGET, MAX_TARGET]``; not on a task with no
            accuracy promise.
        review_dataset_name: Sets ``Routing``: the corpus run that routes low-confidence
            rows to a review DataSet of this name (which must differ from
            ``dataset_name``).
        graders: Summarization only: grader model ids or ``{ModelId, ReasoningEffort?}``.
        hub_name: ``OutputDataConfig.HubName``.
        kms_key_id: Opt-in: ``OutputDataConfig.KmsKeyId``, the customer KMS key (id, ARN, alias
            or alias ARN) the service encrypts the job's output and staged inputs with.
        vpc_config: Opt-in: the job's ``VpcConfig``, ``{"Subnets": [...], "SecurityGroupIds":
            [...]}`` (1 to 16 subnets, 1 to 5 security groups). The subnets need S3, Bedrock and
            ECR endpoints, since the job has no internet route.
        review_split: ``Routing.Split`` (opt-in): ``"ConflictFirst"`` also writes two review
            manifests, conflict rows and rows to confirm. Needs ``review_dataset_name``.
        human_verify: ``Routing.HumanVerify`` (opt-in): ``True`` makes the job accept no queue row;
            every row goes to a review manifest for a person to verify. Needs ``review_split``.
        confirm_order: ``Routing.ConfirmOrder`` (opt-in): ``"TrainedVoteDoubt"`` puts the confirm
            manifest's rows the trained classifier doubts most first. Needs ``review_split`` and a
            trained vote (``target``).
        confidence_method: ``agreement``, ``stated`` or ``verbalized`` (opt-in).
        confidence_estimator: ``judge`` or ``panel`` (needs ``confidence_method``).
        judge_models: The estimator's models.
        confidence_recalibration: ``platt``.
        optimizer: The in-job search (``{"Mode": "protegi", ...}``), refine rounds only.
        confidence_floor_bypass: Route on the stated confidence alone.
        image_field: Opt-in, ``classification`` and ``detection`` only: the row field naming
            each row's image file (or a list of up to four); ``text_fields`` may then be
            empty. Needs ``image_s3_prefix``; refuses a judge or panel
            ``confidence_estimator``. ``detection`` requires it.
        image_s3_prefix: The ``s3://bucket/prefix/`` folder the image files sit in.
        match_iou: ``detection`` only: ``Config.Detection.MatchIoU``, 0.5 to 0.9.
        image_quality: Opt-in, needs ``image_field``: ``Config.ImageQuality.Gate``,
            ``fixed`` or ``learned`` (``learned`` needs evaluation data).
        image_demos_per_class: Opt-in, classification with ``image_field`` and evaluation
            data: ``Config.Demos.ImageRetrieval.PerClass`` (1 to 4, or ``"auto"`` for
            the job's default, which fits the per-call image cap), example images
            picked per row from the gold rows; never with ``demos_s3_uri`` or
            ``optimizer``.
        image_embedding_model: ``Config.ImageEmbedding.ModelId``, the Bedrock embedding
            model for ``trained_vote`` and ``image_demos_per_class`` (the job's default
            when unset).
        trained_vote: Opt-in, an image classification corpus run with evaluation data and
            ``target``: ``Config.TrainedVote``, a role (``cascade``, ``agree``,
            ``classifier``) or ``{"Role", "MinGoldRows"}``; never with a confidence
            option or ``optimizer``.
        group_field: ``Config.ImageEmbedding.GroupField``, the row column naming each row's
            subject (patient, plant, device), kept in one fold.
        image_shift_check: Config.ImageEmbedding.ShiftCheck, Withhold (the job's
            default), Warn or Off: what the job does when its gold images differ
            from its queue images.
        masks: Opt-in, image ``classification``: ``Config.Masks`` as an object or
            its JSON text (``Field`` and ``Format`` required; ``shapes.Masks``).
            Each row's given mask is kept, changed or sent to review. ``ClassView``
            ``overlay`` shows the jury the row image with the given mask drawn on it.
        review_contradicted_labels: Opt-in, ``classification`` with gold rows and a target:
            ``Config.Routing.ReviewContradictedLabels`` as an object (``{}`` takes the container's
            defaults) or its JSON text, keys ``Share``, ``MinRows``, ``MinCalls``, ``Folds``
            (``shapes.ReviewContradictedLabels``). A row whose call the gold rows contradict goes to
            review. Needs ``review_dataset_name``.
        split_template: Opt-in, needs ``review_split``: ``Config.Routing.SplitTemplate``,
            ``EntityForm`` or ``EntityLayers`` (``ner`` only), the page of the NER review manifests,
            or ``LabelStudio`` (``ner`` or ``classification``), Label Studio import files.
        source_agreement: Opt-in, image ``classification``: ``Config.SourceAgreement`` as an object or
            its JSON text, keys ``Neighbours``, ``MinShare``, ``MinPrecision``
            (``shapes.SourceAgreement``). An accepted row whose nearest gold images carry another
            label goes to review. Needs routing, gold rows and a target.
        ner: Opt-in, ``ner`` only: ``Config.Ner`` as an object or its JSON text, keys
            ``Offsets``, ``AllowOverlap`` and ``MultiType``, each true or false
            (``shapes.Ner``). ``Offsets`` true gives each entity ``start`` and ``end`` in
            Unicode code points, ``end`` excluded, and needs exactly one text field.
        image_embedding: ``Config.ImageEmbedding`` as an ``S.ImageEmbedding`` or an object:
            the way to set ``KeptSample``. A key it sets must not also come from
            ``image_embedding_model``, ``group_field`` or ``image_shift_check``.
        scoring: ``Config.Scoring`` as an ``S.Scoring`` or an object: the way to set
            ``Reruns``, ``SubgroupField``, ``PriorTries``, ``CutoffQuantiles`` and
            ``PerClassCheck``. Its ``Target``, when set, is ``target``; graders come from
            ``graders``. ``image_field`` may likewise be an ``S.ImageField`` (with
            ``Residency``), with ``image_s3_prefix`` left ``None``.

    Returns:
        ``{"DatasetName", "GenerationConfig", "OutputDataConfig"}`` in the schema 2.0.0
        shape.

    Raises:
        LabelingRequestError: Any check fails; the message names the request field.

    Example::

        request = {
            "task": "classification",
            "text_fields": ["text"],
            "spec_s3_uri": "s3://b/spec.md",
            "model_ids": ["us.anthropic.claude-sonnet-4-6"],
            "dataset_name": "tickets-dev-r1",
            "output_s3_uri": "s3://b/out/",
            "input_s3_uri": "s3://b/dev.jsonl",
            "eval_s3_uri": "s3://b/dev.jsonl",
            "label_field": "gt_label",
        }
        doc = build_labeling_request(**request)
        to_dataset_job_config(doc).dataset_options.text_fields
        # ['text']
    """
    type_value = labeling_type(task)
    validate_dataset_name(dataset_name)
    target, scoring_extra = _scoring_config(scoring, target)
    # TextFields: non-empty, non-blank, distinct, and no name the output or the review
    # file reserves (the container rejects those; reviewers would never see such a column).
    image = _image_config(
        task=task,
        image_field=image_field,
        image_s3_prefix=image_s3_prefix,
        match_iou=match_iou,
        confidence_method=confidence_method,
        confidence_estimator=confidence_estimator,
    )
    if not isinstance(text_fields, (list, tuple)) or (not text_fields and not image):
        raise LabelingRequestError("TextFields is required: the input field(s) to label from")
    fields = []
    for f in text_fields:
        if not isinstance(f, str) or not f.strip():
            raise LabelingRequestError("TextFields entries must be non-blank field names")
        if f in fields:
            raise LabelingRequestError(f"TextFields repeats {f!r}")
        fields.append(f)
    if image and image["ImageField"]["Field"] in fields:
        raise LabelingRequestError(
            f"ImageField.Field {image['ImageField']['Field']!r} is also a TextFields entry"
        )
    clash = reserved_text_field_conflicts(fields, PREDICTION_FIELDS[task])
    if clash:
        why = "; ".join(f"{f}: {reserved_field_reason(f, PREDICTION_FIELDS[task])}" for f in clash)
        raise LabelingRequestError(
            f"TextFields {', '.join(clash)} are reserved column names ({why}). Copy each "
            "column to a new name (for example `source` to `evidence`) in the corpus and "
            "the seed, and pass the new name"
        )
    # One input channel.
    if bool(input_s3_uri) == bool(input_dataset_arn):
        raise LabelingRequestError(
            "exactly one of InputDataS3Uri (--input s3://...) and InputDatasetArn "
            "(--input arn:...) names the rows to label"
        )
    if input_s3_uri:
        _check_s3_uri(input_s3_uri, "InputDataS3Uri")
    else:
        _check_dataset_arn(input_dataset_arn, "InputDatasetArn")
    _check_s3_uri(spec_s3_uri, "DatasetSpecification.SpecS3Uri")
    _check_s3_uri(output_s3_uri, f"OutputDataConfig.{output_field_name}")
    # The panel.
    if not isinstance(model_ids, (list, tuple)) or not model_ids:
        raise LabelingRequestError(
            "ModelConfig.SampleGenerationModelConfigs needs at least one model"
        )
    models = [m for m in model_ids if isinstance(m, str) and m.strip()]
    if len(models) != len(model_ids):
        raise LabelingRequestError("a model id is blank")
    if len(models) > MAX_JURORS:
        raise LabelingRequestError(
            f"ModelConfig.SampleGenerationModelConfigs takes at most {MAX_JURORS} models, got {len(models)}"
        )
    if len(set(models)) != len(models):
        raise LabelingRequestError("ModelConfig.SampleGenerationModelConfigs repeats a model id")
    routing = review_dataset_name is not None
    if review_split is not None and (not routing or review_split not in S.ROUTING_SPLIT_MODES):
        raise LabelingRequestError(
            f"Routing.Split must be one of {list(S.ROUTING_SPLIT_MODES)} and needs "
            f"review_dataset_name, got {review_split!r}"
        )
    if (split_template is not None or review_contradicted_labels is not None) and not routing:
        raise LabelingRequestError(
            "Routing.SplitTemplate and Routing.ReviewContradictedLabels need review_dataset_name"
        )
    if human_verify is not None and (
        not isinstance(human_verify, bool) or (human_verify and review_split is None)
    ):
        raise LabelingRequestError(
            f"Routing.HumanVerify must be true or false and needs review_split, got {human_verify!r}"
        )
    if confirm_order is not None and (
        confirm_order not in S.ROUTING_CONFIRM_ORDERS or review_split is None
    ):
        raise LabelingRequestError(
            f"Routing.ConfirmOrder must be one of {list(S.ROUTING_CONFIRM_ORDERS)} and needs "
            f"review_split, got {confirm_order!r}"
        )
    if routing:
        validate_dataset_name(review_dataset_name, "Routing.ReviewDatasetName")
        # Compared case-insensitively, as the control plane's labeling validation does
        # (JobRequestValidator: equalsIgnoreCase).
        if review_dataset_name.casefold() == dataset_name.casefold():
            raise LabelingRequestError(
                "Routing.ReviewDatasetName must differ from DatasetName (ignoring case): the "
                "job registers two DataSets, so it needs two names"
            )
        if task == "detection" and confidence_method in S.BOX_CONFIDENCE_METHODS:
            if len(models) != 1:
                raise LabelingRequestError(
                    f"labeling.detection with Confidence.Method stated labels a corpus run "
                    f"(Routing) with one model, no jury; got {len(models)} (--jury-models)"
                )
        elif task in VOTE_TASKS and (confidence_method == VERBALIZED or confidence_estimator):
            if len(models) != 1:
                raise LabelingRequestError(
                    f"Confidence.Method verbalized and a judge or panel Estimator label a "
                    f"corpus run (Routing) with one model, no jury; got {len(models)} "
                    f"(--jury-models)"
                )
        elif task in VOTE_TASKS and len(models) < MIN_JURORS:
            raise LabelingRequestError(
                f"a corpus run (Routing) on labeling.{task} votes a jury of at least "
                f"{MIN_JURORS} models; got {len(models)} (--jury-models)"
            )
        if task in RESAMPLE_TASKS and len(models) != 1:
            raise LabelingRequestError(
                f"a corpus run on labeling.{task} resamples one model (its confidence is "
                f"the resample agreement); got {len(models)} models"
            )
    elif len(models) != 1:
        raise LabelingRequestError(
            "a job without Routing (a refine round) runs one model; the service would use "
            f"only the first of the {len(models)} given. Pass a single --generation-model-id"
        )
    if task == "summarization" and len(models) != 1:
        raise LabelingRequestError(
            f"labeling.summarization runs one model (no vote); got {len(models)}"
        )
    # Evaluation data.
    has_eval = bool(eval_s3_uri) or bool(eval_dataset_arn)
    if eval_s3_uri and eval_dataset_arn:
        raise LabelingRequestError("EvaluationData takes S3Uri or DatasetArn, not both")
    if has_eval and task == "summarization":
        raise LabelingRequestError(
            "labeling.summarization takes no EvaluationData: Scoring.Graders grade each "
            "summary against its own source text"
        )
    if has_eval:
        if not isinstance(label_field, str) or not label_field.strip():
            raise LabelingRequestError("EvaluationData.LabelField is required with evaluation data")
        if label_field in fields or (image and label_field == image["ImageField"]["Field"]):
            raise LabelingRequestError(
                f"EvaluationData.LabelField {label_field!r} is also a TextFields or ImageField "
                "entry; gold must not be an input the labeler reads"
            )
        if eval_s3_uri:
            _check_s3_uri(eval_s3_uri, "EvaluationData.S3Uri")
        else:
            _check_dataset_arn(eval_dataset_arn, "EvaluationData.DatasetArn")
    # Scoring.
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, (int, float)):
            raise LabelingRequestError("Scoring.Target must be a number")
        if not MIN_TARGET - 1e-9 <= float(target) <= MAX_TARGET + 1e-9:
            raise LabelingRequestError(
                f"Scoring.Target must be between {MIN_TARGET} and {MAX_TARGET}, got {target}; "
                "a lower target means labels with no accuracy promise (send no --target)"
            )
        if task in NO_PROMISE_TASKS:
            raise LabelingRequestError(
                f"labeling.{task} ships without an accuracy promise, so it takes no "
                "Scoring.Target; its cutoff is the fixed 0.85 bar"
            )
    grader_cfgs = _graders_config(list(graders or []))
    if demos_s3_uri:
        _check_s3_uri(demos_s3_uri, "Demos.S3Uri")

    config = {"TextFields": fields}
    if image:
        config.update(image)
    features = _image_features_config(
        image_quality=image_quality,
        image_demos_per_class=image_demos_per_class,
        image_embedding_model=image_embedding_model,
        trained_vote=trained_vote,
        group_field=group_field,
        image_shift_check=image_shift_check,
        image_embedding=image_embedding,
    )
    if masks is not None:
        features["Masks"] = _masks_config(masks)
    if source_agreement is not None:
        features["SourceAgreement"] = _object_config(source_agreement, "SourceAgreement")
    gold_features = sorted(set(features) - {"ImageQuality"})
    if gold_features and task != "classification":
        raise LabelingRequestError(
            f"{', '.join(gold_features)} are supported for labeling.classification only, not "
            f"labeling.{task}"
        )
    if ner is not None:
        if task != "ner":
            raise LabelingRequestError(
                f"Ner is supported for labeling.ner only, not labeling.{task}"
            )
        config["Ner"] = _ner_config(ner)
        _check_typed_options(type_value, config)
    if demos_s3_uri and "Demos" in features:
        raise LabelingRequestError(
            "Demos takes one source: S3Uri (a demos file) or ImageRetrieval "
            "(image_demos_per_class), not both"
        )
    if demos_s3_uri:
        config["Demos"] = {"S3Uri": demos_s3_uri}
    if has_eval:
        ev = {"LabelField": label_field}
        if eval_s3_uri:
            ev["S3Uri"] = eval_s3_uri
        else:
            ev["DatasetArn"] = eval_dataset_arn
        config["EvaluationData"] = ev
    scoring = {}
    if target is not None:
        scoring["Target"] = float(target)
    if grader_cfgs:
        scoring["Graders"] = grader_cfgs
    scoring.update(scoring_extra)
    if scoring:
        config["Scoring"] = scoring
    if (
        confidence_estimator or judge_models or confidence_recalibration or confidence_floor_bypass
    ) and confidence_method is None:
        raise LabelingRequestError(
            "Confidence.Estimator, Models, Recalibration and FloorBypass need "
            "Confidence.Method (--confidence-method)"
        )
    if task == "detection" and (
        judge_models or confidence_recalibration or confidence_floor_bypass
    ):
        raise LabelingRequestError(
            "labeling.detection takes only Confidence.Method stated: one model states a "
            "confidence for each box"
        )
    if optimizer is not None and (not isinstance(optimizer, dict) or routing):
        raise LabelingRequestError(
            "Config.Optimizer is an object (Mode protegi) on a refine " "round, never with Routing"
        )
    if confidence_method is not None:
        config["Confidence"] = {"Method": confidence_method}
        for key, value in (
            ("Estimator", confidence_estimator),
            ("Models", [{"ModelId": m} for m in judge_models or []] or None),
            ("Recalibration", confidence_recalibration),
            ("FloorBypass", confidence_floor_bypass or None),
        ):
            if value:
                config["Confidence"][key] = value
    if optimizer is not None:
        config["Optimizer"] = dict(optimizer)
    if routing:
        config["Routing"] = {"ReviewDatasetName": review_dataset_name}
        if review_split is not None:
            config["Routing"]["Split"] = review_split
        if human_verify:
            config["Routing"]["HumanVerify"] = True
        if split_template is not None:
            config["Routing"]["SplitTemplate"] = split_template
        if review_contradicted_labels is not None:
            config["Routing"]["ReviewContradictedLabels"] = _object_config(
                review_contradicted_labels, "ReviewContradictedLabels"
            )
        if confirm_order is not None:
            if "TrainedVote" not in features:
                raise LabelingRequestError(
                    "Routing.ConfirmOrder needs a trained vote: the doubt is the trained classifier's"
                )
            config["Routing"]["ConfirmOrder"] = confirm_order
    group = (features.get("ImageEmbedding") or {}).get("GroupField")
    if group and reserved_text_field_conflicts([group], PREDICTION_FIELDS[task]):
        raise LabelingRequestError(
            f"ImageEmbedding.GroupField {group!r} is a reserved column name "
            f"({reserved_field_reason(group, PREDICTION_FIELDS[task])})"
        )
    if (
        features
        or scoring_extra
        or split_template is not None
        or review_contradicted_labels is not None
        or "Residency" in (image.get("ImageField") or {})
    ):
        config.update(features)
        _check_typed_options(type_value, config)
    generation_config = {
        "DatasetSpecification": {"SpecS3Uri": spec_s3_uri},
        "DatasetOptions": {"Type": type_value, "Config": config},
        "ModelConfig": {"SampleGenerationModelConfigs": [_model_config(m) for m in models]},
    }
    if input_s3_uri:
        generation_config["InputDataS3Uri"] = input_s3_uri
    else:
        generation_config["InputDatasetArn"] = input_dataset_arn
    output_data_config = {output_field_name: output_s3_uri}
    if hub_name:
        output_data_config["HubName"] = hub_name
    if kms_key_id is not None:
        output_data_config["KmsKeyId"] = _check_kms_key_id(kms_key_id)
    document = {
        "DatasetName": dataset_name,
        "GenerationConfig": generation_config,
        "OutputDataConfig": output_data_config,
    }
    if vpc_config is not None:
        document["VpcConfig"] = _check_vpc_config(vpc_config)
    return document


def to_job_config_kwargs(document):
    """The DatasetJobConfig keyword arguments for a request document."""
    kwargs = {
        "dataset_name": document["DatasetName"],
        "generation_config": document["GenerationConfig"],
        "output_data_config": document["OutputDataConfig"],
        "schema_version": LABELING_SCHEMA_VERSION,
    }
    if "VpcConfig" in document:
        kwargs["vpc_config"] = document["VpcConfig"]
    return kwargs


def request_summary(document):
    """The one-line facts of a request, for an approval summary and the run log.

    Task, panel, routing, target, whether gold rides along; an opt-in option is listed
    only when the request carries it.
    """
    gc = document["GenerationConfig"]
    cfg = gc["DatasetOptions"]["Config"]
    summary = {
        "task": task_of_type(gc["DatasetOptions"]["Type"]),
        "dataset_name": document["DatasetName"],
        "text_fields": list(cfg["TextFields"]),
        "models": [m["ModelId"] for m in gc["ModelConfig"]["SampleGenerationModelConfigs"]],
        "routing": (cfg.get("Routing") or {}).get("ReviewDatasetName"),
        "target": (cfg.get("Scoring") or {}).get("Target"),
        "graders": [g["ModelId"] for g in (cfg.get("Scoring") or {}).get("Graders") or []],
        "evaluation_data": cfg.get("EvaluationData"),
        "demos": (cfg.get("Demos") or {}).get("S3Uri"),
        "input": gc.get("InputDataS3Uri") or gc.get("InputDatasetArn"),
        "spec": gc["DatasetSpecification"]["SpecS3Uri"],
        "output": document["OutputDataConfig"].get("S3OutputPath")
        or document["OutputDataConfig"].get("OutputS3Uri"),
    }
    if "ImageField" in cfg:
        summary["image_field"] = cfg["ImageField"]
    if "Detection" in cfg:
        summary["detection"] = cfg["Detection"]
    for key, name in (
        ("ImageQuality", "image_quality"),
        ("ImageEmbedding", "image_embedding"),
        ("TrainedVote", "trained_vote"),
        ("Masks", "masks"),
        ("Ner", "ner"),
        ("SourceAgreement", "source_agreement"),
    ):
        if key in cfg:
            summary[name] = cfg[key]
    if "ImageRetrieval" in (cfg.get("Demos") or {}):
        summary["image_retrieval"] = cfg["Demos"]["ImageRetrieval"]
    if "Confidence" in cfg:
        summary["confidence_method"] = cfg["Confidence"]["Method"]
        for key, name in (
            ("Estimator", "confidence_estimator"),
            ("Models", "judge_models"),
            ("Recalibration", "confidence_recalibration"),
            ("FloorBypass", "confidence_floor_bypass"),
        ):
            if key in cfg["Confidence"]:
                summary[name] = cfg["Confidence"][key]
    if "Optimizer" in cfg:
        summary["optimizer"] = cfg["Optimizer"]
    return summary


_OPTIONS_CLASSES = {
    "classification": S.ClassificationLabelingOptions,
    "detection": S.DetectionLabelingOptions,
    "ner": S.NerLabelingOptions,
    "qa": S.QaLabelingOptions,
    "ordinal": S.OrdinalLabelingOptions,
    "llm_judge": S.LlmJudgeLabelingOptions,
    "summarization": S.SummarizationLabelingOptions,
}


def _judge(value: Any) -> S.JudgeModel:
    if isinstance(value, dict):
        return S.JudgeModel(
            model_id=value["ModelId"], reasoning_effort=value.get("ReasoningEffort")
        )
    return S.JudgeModel(model_id=value)


def _check_typed_options(type_value, config):
    """Run the typed options' combination rules on a request's ``Config``.

    The image keys have rules across several keys (each needs ``ImageField``,
    the trained vote needs gold rows, routing and a target, and so on); they live once,
    in :mod:`~.shapes`, and are raised here as :class:`LabelingRequestError`.
    """
    document = {"GenerationConfig": {"DatasetOptions": {"Type": type_value, "Config": config}}}
    try:
        labeling_options_from_document(document)
    except ValidationError as e:
        err = e.errors()[0]
        msg = err["msg"].removeprefix("Value error, ")
        if err["type"] != "value_error" and err.get("loc"):
            msg = f"{'.'.join(map(str, err['loc']))}: {msg}"
        raise LabelingRequestError(msg) from None


def labeling_options_from_document(document: Dict[str, Any]) -> S.LabelingOptions:
    """The typed ``*LabelingOptions`` behind a request document's ``DatasetOptions``.

    Args:
        document: :func:`build_labeling_request`'s return.

    Returns:
        The options object for the document's task; its ``to_dataset_options()`` equals
        the document's ``GenerationConfig.DatasetOptions``.
    """
    options = document["GenerationConfig"]["DatasetOptions"]
    task = task_of_type(options["Type"])
    cfg = options["Config"]
    kwargs: Dict[str, Any] = {"text_fields": list(cfg["TextFields"])}
    if cfg.get("ImageField"):
        # Closed object: every key reaches the typed field (Residency too) or fails by name.
        kwargs["image_field"] = S.ImageField(**cfg["ImageField"])
    demos = cfg.get("Demos")
    if demos is not None:
        # Closed objects: S.X(**obj) names a stray sub-key (extra="forbid") instead of
        # dropping it, and an empty Demos fails "exactly one of".
        demos = dict(demos)
        if demos.get("ImageRetrieval") is not None:
            demos["ImageRetrieval"] = S.ImageRetrieval(**demos["ImageRetrieval"])
        kwargs["demos"] = S.Demos(**demos)
    for key, name, cls in (
        ("ImageQuality", "image_quality", S.ImageQuality),
        ("ImageEmbedding", "image_embedding", S.ImageEmbedding),
    ):
        if cfg.get(key) is not None:
            kwargs[name] = cls(**cfg[key])
    if cfg.get("TrainedVote") is not None:
        kwargs["trained_vote"] = S.TrainedVote(**cfg["TrainedVote"])
    if cfg.get("Masks") is not None:
        kwargs["masks"] = S.Masks(**cfg["Masks"])
    if cfg.get("Ner") is not None:
        kwargs["ner"] = S.Ner(**cfg["Ner"])
    if cfg.get("SourceAgreement") is not None:
        kwargs["source_agreement"] = S.SourceAgreement(**cfg["SourceAgreement"])
    if cfg.get("Routing"):
        kwargs["routing"] = S.Routing(
            review_dataset_name=cfg["Routing"]["ReviewDatasetName"],
            split=cfg["Routing"].get("Split"),
            human_verify=cfg["Routing"].get("HumanVerify"),
            split_template=cfg["Routing"].get("SplitTemplate"),
            review_contradicted_labels=cfg["Routing"].get("ReviewContradictedLabels"),
            confirm_order=cfg["Routing"].get("ConfirmOrder"),
        )
    scoring = cfg.get("Scoring") or {}
    if task == "summarization":
        kwargs["graders"] = [
            S.Grader(
                model_id=_grader_entry(g)["ModelId"],
                reasoning_effort=g.get("ReasoningEffort"),
            )
            for g in scoring.get("Graders") or []
        ]
    else:
        ev = cfg.get("EvaluationData")
        if ev:
            kwargs["evaluation_data"] = S.EvaluationData(
                label_field=ev["LabelField"],
                s3_uri=ev.get("S3Uri"),
                dataset_arn=ev.get("DatasetArn"),
            )
        if scoring and scoring.get("Target") is None:
            # The container refuses a Scoring without Target; dropping the block would
            # run the job uncertified with its other Scoring keys gone.
            raise LabelingRequestError(
                "DatasetOptions.Config.Scoring needs Target (the accuracy to certify); "
                "nothing was submitted"
            )
        if scoring.get("Target") is not None:
            reruns = scoring.get("Reruns")
            # Attempt is the service's run number, written at CreateJob: a resubmitted
            # document drops it. Any other key reaches the typed field or fails by name.
            kwargs["scoring"] = S.Scoring(
                target=float(scoring["Target"]),
                reruns=(
                    S.Reruns(**{k: v for k, v in reruns.items() if k != "Attempt"})
                    if reruns
                    else None
                ),
                subgroup_field=scoring.get("SubgroupField"),
                prior_tries=scoring.get("PriorTries"),
                cutoff_quantiles=scoring.get("CutoffQuantiles"),
                per_class_check=scoring.get("PerClassCheck"),
            )
    conf = cfg.get("Confidence")
    if conf:
        kwargs["confidence"] = S.Confidence(
            method=conf["Method"],
            estimator=conf.get("Estimator"),
            models=[_judge(m) for m in conf["Models"]] if conf.get("Models") else None,
            recalibration=conf.get("Recalibration"),
            floor_bypass=conf.get("FloorBypass"),
        )
    opt = cfg.get("Optimizer")
    if opt:
        kwargs["optimizer"] = S.Optimizer(
            mode=opt["Mode"],
            teacher_model=_judge(opt["TeacherModel"]) if opt.get("TeacherModel") else None,
            seed=opt.get("Seed"),
            parser=opt.get("Parser"),
            elicitation=opt.get("Elicitation"),
        )
    if cfg.get("Detection") is not None:
        kwargs["detection"] = S.Detection(match_iou=cfg["Detection"].get("MatchIoU"))
    rev = cfg.get("Review")
    # An empty Review is a review-only job with every default (the container reads it so).
    if rev is not None:
        kwargs["review"] = S.Review(
            label_field=rev.get("LabelField"),
            scope=rev.get("Scope"),
            predictions_s3_uris=rev.get("PredictionsS3Uris"),
            rules_s3_uri=rev.get("RulesS3Uri"),
            judge_models=(
                [_judge(m) for m in rev["JudgeModels"]] if rev.get("JudgeModels") else None
            ),
            judge_scope=rev.get("JudgeScope"),
            max_judge_rows=rev.get("MaxJudgeRows"),
            estimate_only=rev.get("EstimateOnly"),
        )
    unmapped = sorted(set(cfg) - _MAPPED_CONFIG_KEYS)
    if unmapped:
        # A key this does not map would be dropped from the job silently: refuse it.
        raise LabelingRequestError(
            f"DatasetOptions.Config carries {', '.join(unmapped)}, which the typed "
            "options do not take; nothing was submitted"
        )
    options = _OPTIONS_CLASSES[task](**kwargs)
    lost = _lost_keys(cfg, options.to_dataset_options()["Config"])
    if lost:
        # The mapping above reads some objects key by key: a key it does not read (a stray
        # key, an empty object or list, or a key this task does not take) would leave the
        # job without an error. Refuse it by name instead.
        raise LabelingRequestError(
            f"DatasetOptions.Config carries {', '.join(lost)}, which the typed options do "
            "not take; nothing was submitted"
        )
    return options


# Keys the service writes, which a resubmitted document drops on purpose.
_SERVICE_WRITTEN = frozenset({"Scoring.Reruns.Attempt"})


def _lost_keys(sent: Any, built: Any, path: str = "") -> list:
    """Key paths set (not None) in ``sent`` with no key in ``built``. Values may differ."""
    lost = []
    if isinstance(sent, dict):
        built = built if isinstance(built, dict) else {}
        for key, value in sent.items():
            sub = f"{path}.{key}" if path else key
            if value is None or sub in _SERVICE_WRITTEN:
                continue
            if key not in built:
                lost.append(sub)
            else:
                lost.extend(_lost_keys(value, built[key], sub))
    elif isinstance(sent, list) and isinstance(built, list):
        if len(built) < len(sent):
            lost.append(f"{path}[{len(built)}:]")
        for i, entry in enumerate(sent[: len(built)]):
            lost.extend(_lost_keys(entry, built[i], f"{path}[{i}]"))
    return lost


def _grader_entry(value: Any) -> Dict[str, Any]:
    """A ``Scoring.Graders`` entry, which must be an object with ModelId."""
    if not isinstance(value, dict):
        raise LabelingRequestError(
            "DatasetOptions.Config.Scoring.Graders[] entries are objects with ModelId; "
            "nothing was submitted"
        )
    if "TargetTokensPerMinute" in value:
        raise LabelingRequestError(_GRADER_TPM_REFUSED)
    return value


# Every Config key labeling_options_from_document carries into the typed options.
_MAPPED_CONFIG_KEYS = frozenset(
    {
        "TextFields",
        "Ner",
        "SourceAgreement",
        "ImageField",
        "ImageQuality",
        "ImageEmbedding",
        "TrainedVote",
        "Masks",
        "Detection",
        "Demos",
        "Routing",
        "Scoring",
        "EvaluationData",
        "Confidence",
        "Optimizer",
        "Review",
    }
)


def to_dataset_job_config(document: Dict[str, Any], sagemaker_session=None) -> DatasetJobConfig:
    """The :class:`DatasetJobConfig` for a request document, with typed ``dataset_options``.

    The document's ``GenerationConfig.DatasetOptions`` becomes the typed options object
    (:func:`labeling_options_from_document`); everything else passes through as the raw
    request, pinned to ``LABELING_SCHEMA_VERSION``.

    Args:
        document: :func:`build_labeling_request`'s return.
        sagemaker_session: The region-bound session the job runs under.

    Returns:
        The config to hand to ``DataPreparer.generate``.
    """
    gc = {k: v for k, v in document["GenerationConfig"].items() if k != "DatasetOptions"}
    kwargs = {
        "dataset_name": document["DatasetName"],
        "generation_config": gc,
        "output_data_config": document["OutputDataConfig"],
        "schema_version": LABELING_SCHEMA_VERSION,
        "dataset_options": labeling_options_from_document(document),
    }
    if "VpcConfig" in document:
        kwargs["vpc_config"] = document["VpcConfig"]
    if sagemaker_session is not None:
        kwargs["sagemaker_session"] = sagemaker_session
    return DatasetJobConfig(**kwargs)


# The request options this release adds, marked experimental on the request builder and on
# prepare_round: a caller who passes one gets a SageMakerExperimentalWarning.
EXPERIMENTAL_REQUEST_OPTIONS = (
    "kms_key_id",
    "vpc_config",
    "image_field",
    "image_s3_prefix",
    "match_iou",
    "image_quality",
    "image_demos_per_class",
    "image_embedding_model",
    "trained_vote",
    "group_field",
    "image_shift_check",
    "masks",
    "review_split",
    "human_verify",
    "review_contradicted_labels",
    "split_template",
    "source_agreement",
    "confirm_order",
    "ner",
    "image_embedding",
    "scoring",
)


def _mark_experimental_options(fn):
    """``fn`` with each of :data:`EXPERIMENTAL_REQUEST_OPTIONS` marked experimental."""
    for name in EXPERIMENTAL_REQUEST_OPTIONS:
        fn = experimental_parameter(name, since=S.EXPERIMENTAL_SINCE, note=S.EXPERIMENTAL_NOTE)(fn)
    return fn


build_labeling_request = _mark_experimental_options(build_labeling_request)
