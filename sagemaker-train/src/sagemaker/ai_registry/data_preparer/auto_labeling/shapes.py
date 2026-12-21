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
"""Typed auto-labeling options for ``DataPreparer.generate``.

A SyntheticDataGeneration job runs in auto-labeling mode when its request
carries ``GenerationConfig.DatasetOptions`` with a ``labeling.*`` ``Type``. The
published v2 schema declares that envelope as ``{Type, Config}`` where ``Config``
is an *open* object: the front door puts no structure inside it, so a raw-dict
caller gets no field names from the SDK and a misspelled or misplaced key only
surfaces as a 400 at ``CreateJob``. These classes are the typed surface over
that bag — one class per labeling ``Type``, with ``extra="forbid"`` so a wrong
field name fails where it was typed.

Pass one as ``DatasetJobConfig(dataset_options=...)`` and it serializes into
``GenerationConfig.DatasetOptions``. The raw dict stays supported as the escape
hatch (``generation_config={"DatasetOptions": {...}}``), but not both at once.

Value ranges are deliberately *not* duplicated here: the service validates
``Scoring.Target`` bounds, the grader count, the ``ReasoningEffort`` enum, and
DataSet ownership at ``CreateJob``, and it stays the single source of truth for
them. What this module adds is field names, nesting, and the per-task rules that
change the shape of the request (summarization grades with ``Graders`` and takes
no ``EvaluationData``; every other task scores against gold with a ``Target``).

Example::

    from sagemaker.ai_registry import (
        ClassificationLabelingOptions,
        DataPreparer,
        DatasetJobConfig,
        EvaluationData,
        Routing,
        Scoring,
    )

    config = DatasetJobConfig(
        dataset_name="support-tickets-labeled",
        generation_config={
            "InputDataS3Uri": "s3://my-bucket/tickets/",
            "DatasetSpecification": {"SpecS3Uri": "s3://my-bucket/label-spec.md"},
            # Routing this task votes a jury, which needs two models — see below.
            "ModelConfig": {
                "SampleGenerationModelConfigs": [
                    {"ModelId": "us.anthropic.claude-sonnet-4-6"},
                    {"ModelId": "openai.gpt-oss-120b-1:0"},
                ]
            },
        },
        dataset_options=ClassificationLabelingOptions(
            text_fields=["subject", "body"],
            evaluation_data=EvaluationData(
                s3_uri="s3://my-bucket/gold.jsonl", label_field="label"
            ),
            scoring=Scoring(target=0.90),
            routing=Routing(review_dataset_name="support-tickets-review"),
        ),
    )

    dataset = DataPreparer.generate(config)

How many generation models a labeling job needs depends on the task and on
whether it routes, and the count lives in ``GenerationConfig.ModelConfig``
rather than in these classes. With ``Routing`` set, a vote task
(``classification``, ``ner``, ``qa``) decides each label by juror agreement and
needs at least two ``SampleGenerationModelConfigs``, while ``ordinal`` and
``llm_judge`` resample a single model and take at most one. Without ``Routing``,
and for ``summarization``, one model labels alone and the count is
unconstrained. The service enforces this at ``CreateJob``.

Summarization is the one task shaped differently — graders instead of gold::

    from sagemaker.ai_registry import (
        Grader,
        SummarizationLabelingOptions,
    )

    options = SummarizationLabelingOptions(
        text_fields=["article"],
        graders=[Grader(model_id="us.anthropic.claude-sonnet-4-6")],
    )

Classification alone takes three opt-in options, each off when unset:
:class:`Confidence` (how the job scores its confidence), :class:`Optimizer` (a
spec search inside a refine-round job) and :class:`Review` (a review-only run
over labeled seed rows that labels nothing and registers no DataSet)::

    from sagemaker.ai_registry import Confidence, JudgeModel, Review

    judged = ClassificationLabelingOptions(
        text_fields=["subject", "body"],
        confidence=Confidence(
            method="verbalized",
            estimator="judge",
            models=[JudgeModel(model_id="us.anthropic.claude-sonnet-4-6")],
        ),
    )
    review = ClassificationLabelingOptions(
        text_fields=["subject", "body"],
        review=Review(label_field="gt_label", scope="seed"),
    )

Classification can also label images. ``image_field`` names the row column that
holds an image file name (or a list of up to four) and the ``s3://bucket/prefix/``
folder the files sit in; ``text_fields`` is then optional (image-only rows)::

    from sagemaker.ai_registry import ImageField

    options = ClassificationLabelingOptions(
        image_field=ImageField(field="image", s3_prefix="s3://my-bucket/images/"),
    )

It refuses ``review`` and a judge or panel ``confidence`` estimator, whose calls do
not carry the image. ``optimizer`` is allowed when its teacher model reads images (the
service checks). Other tasks refuse it.

Four opt-in image options build on it, each off when unset (the shift check is not; see below)::

    from sagemaker.ai_registry import (
        Demos, ImageEmbedding, ImageQuality, ImageRetrieval, TrainedVote,
    )

    options = ClassificationLabelingOptions(
        image_field=ImageField(field="image", s3_prefix="s3://my-bucket/images/"),
        evaluation_data=EvaluationData(label_field="gt_label", s3_uri="s3://b/gold.jsonl"),
        routing=Routing(review_dataset_name="images-review"),
        scoring=Scoring(target=0.9),
        image_quality=ImageQuality(gate="fixed"),          # blank or dark images go to review
        image_embedding=ImageEmbedding(group_field="patient_id"),  # one subject, one fold
        demos=Demos(image_retrieval=ImageRetrieval(per_class=2)),  # examples from gold rows
        trained_vote=TrainedVote(role="cascade"),          # a classifier trained on gold rows
    )

``image_embedding`` is read by ``trained_vote``, ``demos.image_retrieval`` and the shift
check (on by default, ``Withhold``, for any image classification job). The first two
use the gold rows, so they need ``evaluation_data`` and refuse ``optimizer``; the trained
vote also needs ``routing`` and a ``scoring`` target and sets the confidence itself.

Object detection (boxes out) is the other image task. It needs ``image_field``;
``detection`` sets the IoU at which a predicted box matches a gold box::

    options = DetectionLabelingOptions(
        image_field=ImageField(field="image", s3_prefix="s3://my-bucket/images/"),
        detection=Detection(match_iou=0.5),
    )

Detection votes a jury of two or more models by default. With
``confidence=Confidence(method="stated")`` one model labels and states a confidence for
each box; the image's confidence is its lowest box confidence.
"""

from __future__ import absolute_import

import re
from typing import Any, ClassVar, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from sagemaker.ai_registry.data_preparer._case_conversion import _snake_to_pascal
from sagemaker.core.experimental import experimental

# The SDK release the image, mask, NER and review-routing options first ship in, and what
# their experimental mark means for a caller.
EXPERIMENTAL_SINCE = "3.34.0"
EXPERIMENTAL_NOTE = (
    "The labeling service accepts this option only from the service release that supports "
    "it; an older service refuses the job at CreateJob, and the option may still change."
)


MIN_MATCH_IOU = 0.5
MAX_MATCH_IOU = 0.9
IMAGE_TASK_TYPES = ("labeling.classification", "labeling.detection")
# Config.ImageField.Residency values (the container's IMAGE_RESIDENCY).
IMAGE_RESIDENCY = ("Any", "Regional")


# labeling.detection takes Config.Confidence with this Method only: one model states a confidence
# per box (the container's BOX_CONFIDENCE_METHODS).
BOX_CONFIDENCE_METHODS = ("stated",)

# Image options (off when unset, except the shift check). The service holds the same values.
IMAGE_QUALITY_GATES = ("fixed", "learned")
# Config.ImageEmbedding.ShiftCheck: what the job does when its gold images differ from its
# queue images (the container's labeling.shift_check); unset means Withhold (every image classification job runs it).
IMAGE_SHIFT_CHECK_MODES = ("Withhold", "Warn", "Off")
# Config.ImageEmbedding.KeptSample bounds (the container's KEPT_SAMPLE_MIN and KEPT_SAMPLE_MAX,
# the service's KEPT_SAMPLE_MAX): a whole number of kept queue rows a person checks.
MIN_KEPT_SAMPLE, MAX_KEPT_SAMPLE = 1, 500
TRAINED_VOTE_ROLES = ("cascade", "agree", "classifier")
DEFAULT_TRAINED_VOTE_ROLE = "cascade"
# Config.TrainedVote.JuryOn (the container's JURY_ON_VALUES and the service's
# LABELING_TRAINED_VOTE_JURY_ON): "all" (the job's default when unset) asks the jury as each
# role always has; "uncertain" (role cascade or agree) asks it only about the rows under the
# classifier's fold cutoff and keeps its answer only when it is the classifier's label.
TRAINED_VOTE_JURY_ON = ("all", "uncertain")
MIN_TRAINED_VOTE_GOLD_ROWS = 100
MAX_TRAINED_VOTE_GOLD_ROWS = 5000
DEFAULT_TRAINED_VOTE_GOLD_ROWS = 150
# Gold rows each Label Set class needs when the classifier labels rows (Role cascade or
# classifier, or JuryOn "uncertain"): the container's MIN_CLASS_GOLD.
TRAINED_VOTE_MIN_CLASS_GOLD = 5
# The row fields a trained_vote job writes on each labeled row (the container's
# TRAINED_VOTE_ROW_FIELDS), so no input column of that job may carry these names.
TRAINED_VOTE_ROW_FIELDS = (
    "trained_vote_label",
    "trained_vote_probability",
    "decided_by",
    "fold",
    "vote_share",
)

# Config.Scoring.Reruns.MaxAttempts bounds (the service's LABELING_RERUNS_MAX_ATTEMPTS_*),
# and the tasks that take it: the ones that certify (the service's VOTE_LABELING_TYPES).
MIN_RERUN_ATTEMPTS = 1
MAX_RERUN_ATTEMPTS = 20
RERUNS_TASKS = ("labeling.classification", "labeling.ner", "labeling.qa", "labeling.detection")
# Config.Scoring.SubgroupField name length bound (the service's LABELING_SUBGROUP_FIELD_MAX_CHARS).
MAX_SUBGROUP_FIELD_CHARS = 256
# Config.Scoring.PriorTries bounds (the service's LABELING_PRIOR_TRIES_MAX; the lower bound is 1) and
# Config.Scoring.CutoffQuantiles count and fraction bounds (LABELING_CUTOFF_QUANTILES_MAX and
# LABELING_CUTOFF_QUANTILE_MIN; the largest fraction is 1.0).
MAX_PRIOR_TRIES = 10_000
MAX_CUTOFF_QUANTILES = 10
MIN_CUTOFF_QUANTILE = 0.05
# Config.Masks (opt-in, off when unset): each image classification row also carries a
# given segmentation mask; the job keeps it, changes it or sends it to review. The container's
# labeling.config MASKS_* values; the service holds the same (LABELING_MASK_*). A change on one
# side must change the others (the cross-package contract test compares them).
MASKS_KEYS = (
    "Field",
    "Format",
    "GoldField",
    "IoUThreshold",
    "MaxPixels",
    "MaxPolygonPoints",
    "Judge",
    "Corrector",
    "ClassView",
    "ClassHintField",
)
MASK_FORMATS = ("png", "rle", "polygon")
# "sam_agreement" (the container's labeling.mask_quality) is a mask quality model fitted on the
# job's gold rows, so it needs GoldField; "iou_predictor" (the container's labeling.mask_iou_judge)
# predicts each mask's IoU from the gold rows with a conformal keep rule, and needs GoldField too.
MASK_JUDGES = ("none", "sam_agreement", "iou_predictor")
# "edit" (the container's labeling.mask_edit_corrector) moves and resizes the given mask to fit a
# class-text reference; it needs the "iou_predictor" judge and a png or rle format. "edit_safe" keeps the
# "edit" rows and adds a second gate for rows the judge predicts a little higher, with the same needs.
MASK_CORRECTORS = ("none", "edit", "edit_safe")
# Config.Masks.ClassView: what the jury sees for the class. "image" (the job's default) is the
# row image as without masks; "overlay" is the row image with the given mask drawn on it.
MASK_CLASS_VIEWS = ("image", "overlay")
DEFAULT_MASK_CLASS_VIEW = "image"
# The options whose calls send images that carry no mask, so "overlay" refuses them (the
# container's and the service's list): the optimizer, the trained vote, example images picked
# from the gold rows, and a judge or panel confidence estimator.
MASK_OVERLAY_REFUSED = (
    "optimizer",
    "trained_vote",
    "demos.image_retrieval",
    "confidence.estimator",
)
MASK_ROW_FIELDS = ("mask_decision", "mask_reason", "mask_confidence", "mask_output")
MIN_MASK_IOU, MAX_MASK_IOU, DEFAULT_MASK_IOU = 0.5, 0.99, 0.80
MIN_MASK_MAX_PIXELS, MAX_MASK_MAX_PIXELS, DEFAULT_MASK_MAX_PIXELS = 1, 8000 * 8000, 4096 * 4096
MIN_MASK_MAX_POINTS, MAX_MASK_MAX_POINTS, DEFAULT_MASK_MAX_POINTS = 3, 100000, 10000
MAX_MASK_FIELD_CHARS = 128
MIN_RETRIEVAL_PER_CLASS = 1
MAX_RETRIEVAL_PER_CLASS = 4


class _LabelingModel(BaseModel):
    """Shared pydantic configuration for every labeling options class.

    ``alias_generator=_snake_to_pascal`` derives the service's PascalCase key from each
    snake_case field name, so ``s3_uri`` serializes as ``S3Uri`` and no field
    needs a hand-written alias. ``populate_by_name=True`` means a caller may use
    either form on input. ``extra="forbid"`` is the point of the typed layer: a
    stray key is an error here rather than a field the service never sees.

    ``loc_by_alias=False`` keeps validation errors pointing at the attribute the
    caller wrote — without it, a missing ``text_fields`` is reported against
    ``TextFields``, which is not a name the caller used.
    """

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        alias_generator=_snake_to_pascal,
        loc_by_alias=False,
        # ``Grader.model_id`` would otherwise trip pydantic's ``model_`` guard.
        protected_namespaces=(),
    )


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class ImageRetrieval(_LabelingModel):
    """Example images picked per row from the job's gold rows (``Config.Demos.ImageRetrieval``).

    Opt-in, image classification only. For each row the job shows ``per_class``
    labeled gold images of each class, nearest to the row's image by embedding,
    taken only from other folds and never from the row's own subject group.
    ``per_class`` is 1 to 4; unset, the job uses the smaller of 3 and what fits the
    jury's per-call image cap. The job refuses a value that does not fit when it starts.
    """

    per_class: Optional[StrictInt] = None

    @field_validator("per_class")
    @classmethod
    def _per_class_in_range(cls, value: Optional[int]) -> Optional[int]:
        """Hold ``per_class`` to the service's 1 to 4 range."""
        if value is not None and not MIN_RETRIEVAL_PER_CLASS <= value <= MAX_RETRIEVAL_PER_CLASS:
            raise ValueError(
                f"image_retrieval.per_class must be from {MIN_RETRIEVAL_PER_CLASS} to "
                f"{MAX_RETRIEVAL_PER_CLASS}, got {value}"
            )
        return value


class Demos(_LabelingModel):
    """Labeled examples shown to the labeling model (``Config.Demos``).

    Exactly one source: ``s3_uri``, a fixed demos file, or ``image_retrieval``,
    example images picked per row from the gold rows (image classification only).
    """

    s3_uri: Optional[str] = None
    image_retrieval: Optional[ImageRetrieval] = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "Demos":
        """Require exactly one of ``s3_uri`` / ``image_retrieval``."""
        if (self.s3_uri is None) == (self.image_retrieval is None):
            raise ValueError(
                "demos takes exactly one of s3_uri and image_retrieval, not both or neither"
            )
        return self


class EvaluationData(_LabelingModel):
    """Held-out gold rows the accuracy is measured against (``Config.EvaluationData``).

    ``label_field`` names the gold column. The rows come from exactly one
    location — an S3 URI or a Hub DataSet ARN — and the service rejects both or
    neither, so that rule is checked here too. Not valid for summarization,
    which has no gold to compare against.
    """

    label_field: str
    s3_uri: Optional[str] = None
    dataset_arn: Optional[str] = None

    @model_validator(mode="after")
    def _exactly_one_location(self) -> "EvaluationData":
        """Require exactly one of ``s3_uri`` / ``dataset_arn``."""
        if bool(self.s3_uri) == bool(self.dataset_arn):
            raise ValueError(
                "EvaluationData takes exactly one of s3_uri and dataset_arn, not both or neither"
            )
        return self


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class ImageField(_LabelingModel):
    """Where a row's image files live (``Config.ImageField``).

    Opt-in image input for ``labeling.classification``. ``field`` names the row
    column that holds an image file name, or a list of up to four names, relative
    to ``s3_prefix``. ``s3_prefix`` is an ``s3://bucket/prefix/`` in the caller's
    own account and region. The SDK checks the shape only; the service checks the
    bucket, the image count and size caps, and the vision models.
    """

    field: str
    s3_prefix: str
    # ``Config.ImageField.Residency``: ``Regional`` refuses every ``global.`` inference
    # profile among the job's models (labeling, optimizer teacher, embedding), so the
    # images stay in the job's geography; ``Any`` (the job's default when unset) does not.
    residency: Optional[StrictStr] = None

    # The service's rules (LabelingImageFields): a field name of at most 128
    # characters; a valid bucket name; a folder key of at most 1,024 UTF-8 bytes.
    _FIELD_MAX_LENGTH: ClassVar[int] = 128
    _PREFIX_KEY_MAX_BYTES: ClassVar[int] = 1024
    _BUCKET: ClassVar["re.Pattern[str]"] = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")

    @field_validator("field")
    @classmethod
    def _field_not_blank(cls, value: str) -> str:
        """Refuse a blank column name, or one longer than the service allows."""
        if not value.strip():
            raise ValueError("image_field.field must name a row column")
        if len(value) > cls._FIELD_MAX_LENGTH:
            raise ValueError(
                f"image_field.field must be at most {cls._FIELD_MAX_LENGTH} characters"
            )
        return value

    @field_validator("residency")
    @classmethod
    def _residency_is_known(cls, value: Optional[str]) -> Optional[str]:
        """Hold ``residency`` to the service's value set."""
        if value is not None and value not in IMAGE_RESIDENCY:
            raise ValueError(
                f"image_field.residency must be one of {', '.join(IMAGE_RESIDENCY)}, got {value!r}"
            )
        return value

    @field_validator("s3_prefix")
    @classmethod
    def _prefix_is_a_plain_s3_folder(cls, value: str) -> str:
        """Require ``s3://bucket/folder/`` exactly as the service does.

        A valid bucket name and a non-empty folder ending in '/'; no query
        string, fragment, backslash, control character, or empty, '.' or '..'
        folder name; at most 1,024 bytes after the bucket.
        """
        rest = value[len("s3://") :] if value.startswith("s3://") else ""
        bucket, _, key = rest.partition("/")
        bucket_ok = cls._BUCKET.fullmatch(bucket) and ".." not in bucket
        key_ok = key.endswith("/") and len(key.encode("utf-8")) <= cls._PREFIX_KEY_MAX_BYTES
        chars_ok = not any(c in "?#\\" or ord(c) < 32 or ord(c) == 127 for c in value)
        parts_ok = not any(part in ("", ".", "..") for part in key[:-1].split("/"))
        if not (bucket_ok and key_ok and chars_ok and parts_ok):
            raise ValueError(
                "image_field.s3_prefix must be an s3://bucket/folder/ folder ending in '/' in a "
                "valid bucket, at most 1024 bytes after the bucket, with no query string, "
                "fragment, backslash, control character, or empty, '.' or '..' folder name"
            )
        return value


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class Detection(_LabelingModel):
    """Object-detection settings (``Config.Detection``), ``labeling.detection`` only.

    ``match_iou`` is the IoU at which a predicted box matches a gold box, from 0.5 to
    0.9. Unset, the container uses 0.5.
    """

    match_iou: Optional[float] = Field(default=None, alias="MatchIoU")

    @field_validator("match_iou")
    @classmethod
    def _iou_in_range(cls, value: Optional[float]) -> Optional[float]:
        """Hold ``match_iou`` to the service's 0.5 to 0.9 range."""
        if value is not None and not MIN_MATCH_IOU <= value <= MAX_MATCH_IOU:
            raise ValueError(
                f"detection.match_iou must be from {MIN_MATCH_IOU} to {MAX_MATCH_IOU}, got {value}"
            )
        return value


def _check_column_name(value: Optional[str], name: str) -> Optional[str]:
    """Refuse a blank row column name (the rule ``ImageField.field`` follows)."""
    if value is not None and not value.strip():
        raise ValueError(f"{name} must name a row column")
    return value


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class ImageQuality(_LabelingModel):
    """Pixel quality gate run before labeling (``Config.ImageQuality``).

    Opt-in; the object present means on. ``gate`` is ``fixed`` (blank, near-uniform
    and too-dark images are not labeled and go to review) or ``learned`` (the fixed
    rules plus a range fitted on the gold images, so ``evaluation_data`` is needed).
    No model is called. Classification and detection.
    """

    gate: StrictStr

    @field_validator("gate")
    @classmethod
    def _gate_is_known(cls, value: str) -> str:
        """Hold ``gate`` to the service's value set."""
        if value not in IMAGE_QUALITY_GATES:
            raise ValueError(
                f"image_quality.gate must be one of {', '.join(IMAGE_QUALITY_GATES)}, got {value!r}"
            )
        return value


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class ImageEmbedding(_LabelingModel):
    """The Bedrock image-embedding model and subject groups (``Config.ImageEmbedding``).

    Read by ``trained_vote``, ``demos.image_retrieval`` and the shift check, so it is
    refused without one of them (the shift check counts unless ``shift_check`` is Off;
    ``ImageEmbedding(shift_check="Off")`` alone skips the job's default check).
    ``model_id`` is a Bedrock embedding model that takes images; unset,
    the job uses ``amazon.titan-embed-image-v1``. The service checks it against its
    list for the job's region. ``group_field`` names a row column (a patient, plant or
    device id) whose rows are kept in one fold, so no row is scored or shown examples
    by a model that saw its own subject. shift_check says what the job does when
    its gold images differ from its queue images (a label-free check on the same
    embeddings): Withhold withholds the certificate (the job's default), Warn
    keeps it and warns, Off skips the check. Under Withhold a check that
    did not run, or ran on under 100 rows a side, withholds the certificate too.
    ``kept_sample`` (opt-in, off when unset) is a whole number of kept queue rows, 1 to
    500, the job pins at random for a person to check. The job reports the most wrong
    rows the sample may hold and still clear the target, and when the shift check flags
    a met certificate it keeps the certificate pending that sample instead of withholding
    it. It reads the shift check's flag, so it needs ``shift_check`` Withhold (or unset),
    ``routing`` and a ``scoring`` target.
    """

    model_id: Optional[str] = None
    group_field: Optional[str] = None
    shift_check: Optional[str] = None
    kept_sample: Optional[StrictInt] = None

    @field_validator("kept_sample")
    @classmethod
    def _kept_sample_in_range(cls, value: Optional[int]) -> Optional[int]:
        """Hold ``kept_sample`` to the service's 1 to 500 range."""
        if value is not None and not MIN_KEPT_SAMPLE <= value <= MAX_KEPT_SAMPLE:
            raise ValueError(
                f"image_embedding.kept_sample must be a whole number of kept rows from "
                f"{MIN_KEPT_SAMPLE} to {MAX_KEPT_SAMPLE}, got {value}"
            )
        return value

    @model_validator(mode="after")
    def _kept_sample_reads_a_withhold_check(self) -> "ImageEmbedding":
        """``kept_sample`` acts on the shift check's withhold, so Warn and Off refuse it."""
        if self.kept_sample is not None and self.shift_check not in (None, "Withhold"):
            raise ValueError(
                "image_embedding.kept_sample checks the kept rows of a certificate the shift "
                "check would withhold, so it needs shift_check Withhold (the default)"
            )
        return self

    @field_validator("shift_check")
    @classmethod
    def _shift_mode(cls, value: Optional[str]) -> Optional[str]:
        """Hold shift_check to the service's value set."""
        if value is not None and value not in IMAGE_SHIFT_CHECK_MODES:
            raise ValueError(
                "image_embedding.shift_check must be one of "
                f"{', '.join(IMAGE_SHIFT_CHECK_MODES)}, got {value!r}"
            )
        return value

    @field_validator("model_id")
    @classmethod
    def _model_not_blank(cls, value: Optional[str]) -> Optional[str]:
        """Refuse a blank model id (unset means the job's default)."""
        if value is not None and not value.strip():
            raise ValueError("image_embedding.model_id must not be blank; leave it unset")
        return value

    @field_validator("group_field")
    @classmethod
    def _group_not_blank(cls, value: Optional[str]) -> Optional[str]:
        """Refuse a blank column name."""
        return _check_column_name(value, "image_embedding.group_field")


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class TrainedVote(_LabelingModel):
    """A small image classifier trained on the job's gold rows (``Config.TrainedVote``).

    Opt-in, image classification corpus runs only. The job embeds each image, trains
    on the gold rows by 5 cross-fit folds, and uses the classifier as ``role``:
    ``cascade`` (default; the classifier labels the rows it is sure of and the jury
    labels the rest), ``agree`` (the jury labels; a row counts only when the
    classifier agrees) or ``classifier`` (the classifier labels every row). The job
    fails before any labeling call with fewer than ``min_gold_rows`` usable gold rows
    (100 to 5,000, default 150). Needs ``evaluation_data``, ``routing`` and a
    ``scoring`` target; refuses ``confidence``, ``optimizer`` and ``review``.
    ``jury_on`` (opt-in, not sent when unset; the job's default is ``all``) is
    ``uncertain`` to ask the jury only about the rows under the classifier's fold
    cutoff, keeping its answer only when it matches the classifier's label. It needs
    role ``cascade`` or ``agree``: role ``classifier`` asks no jury.
    """

    role: StrictStr = DEFAULT_TRAINED_VOTE_ROLE
    min_gold_rows: StrictInt = DEFAULT_TRAINED_VOTE_GOLD_ROWS
    jury_on: Optional[StrictStr] = None

    @field_validator("role")
    @classmethod
    def _role_is_known(cls, value: str) -> str:
        """Hold ``role`` to the service's value set."""
        if value not in TRAINED_VOTE_ROLES:
            raise ValueError(
                f"trained_vote.role must be one of {', '.join(TRAINED_VOTE_ROLES)}, got {value!r}"
            )
        return value

    @field_validator("min_gold_rows")
    @classmethod
    def _rows_in_range(cls, value: int) -> int:
        """Hold ``min_gold_rows`` to the service's 100 to 5,000 range."""
        if not MIN_TRAINED_VOTE_GOLD_ROWS <= value <= MAX_TRAINED_VOTE_GOLD_ROWS:
            raise ValueError(
                f"trained_vote.min_gold_rows must be from {MIN_TRAINED_VOTE_GOLD_ROWS} to "
                f"{MAX_TRAINED_VOTE_GOLD_ROWS}, got {value}"
            )
        return value

    @field_validator("jury_on")
    @classmethod
    def _jury_on_is_known(cls, value: Optional[str]) -> Optional[str]:
        """Hold ``jury_on`` to the service's value set."""
        if value is not None and value not in TRAINED_VOTE_JURY_ON:
            raise ValueError(
                f"trained_vote.jury_on must be one of {', '.join(TRAINED_VOTE_JURY_ON)}, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _uncertain_needs_a_jury(self) -> "TrainedVote":
        """``jury_on="uncertain"`` narrows the jury's rows; role ``classifier`` has no jury."""
        if self.jury_on == "uncertain" and self.role == "classifier":
            raise ValueError(
                'trained_vote.jury_on "uncertain" needs role cascade or agree; role classifier asks no jury'
            )
        return self


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class Masks(_LabelingModel):
    """Check each row's given segmentation mask (``Config.Masks``), an opt-in option.

    Opt-in, image classification only: needs ``image_field``, and refuses ``review``
    and ``optimizer``. ``field`` names the row column that holds the row's given mask,
    in ``format``: ``png`` (a plain file name of a PNG in the image folder, the size of
    the row's image), ``rle`` (COCO run-length encoding) or ``polygon`` (COCO
    polygons). The job keeps each given mask, changes it, or sends the row to review
    with a reason; the class decision is unchanged. ``gold_field`` names the gold
    rows' true mask (needs ``evaluation_data``); a kept mask counts as right when its
    overlap with the true mask (intersection over union, IoU) is at least
    ``iou_threshold`` (0.5 to 0.99, the job's default 0.80). ``max_pixels`` (1 to
    64,000,000, default 4096 x 4096) and ``max_polygon_points`` (3 to 100,000, default
    10,000) cap one mask; a row over a cap goes to review. ``judge`` and ``corrector``
    name the method: ``none`` sends every mask to review; the judge ``sam_agreement``
    is a mask quality model fitted on the gold rows' true masks, and ``iou_predictor``
    predicts each mask's IoU from them with a conformal keep rule, so both need
    ``gold_field``. The corrector ``edit`` moves and resizes a given mask to fit a class-text
    reference (shift, erode and dilate damage only) and needs the ``iou_predictor`` judge and a
    ``png`` or ``rle`` format; ``edit_safe`` keeps the ``edit`` rows and adds a second gate for rows
    the judge predicts a little higher, with the same needs. ``class_view``
    is what the jury sees for the class: ``image`` (the job's default) is the row
    image, ``overlay`` is the row image with the given mask drawn on it, so the jury
    classifies the marked object. ``overlay`` refuses ``optimizer``, ``trained_vote``,
    ``demos.image_retrieval`` and a ``confidence.estimator``, whose calls send images
    without the mask; the job also needs one image per row and sends a row whose mask
    it cannot draw to review. ``class_hint_field`` names a row column with the class the
    customer supplies for each mask (gold rows too): a row whose labeled class differs
    from it goes to review, and the certificate scores the gold rows by the same rule.
    Unset keys take the job's defaults and are not sent.
    """

    field: StrictStr
    format: StrictStr
    gold_field: Optional[StrictStr] = None
    iou_threshold: Optional[float] = Field(default=None, alias="IoUThreshold")
    max_pixels: Optional[StrictInt] = None
    max_polygon_points: Optional[StrictInt] = None
    judge: Optional[StrictStr] = None
    corrector: Optional[StrictStr] = None
    class_view: Optional[StrictStr] = None
    class_hint_field: Optional[StrictStr] = None

    @field_validator("field", "gold_field", "class_hint_field")
    @classmethod
    def _named(cls, value: Optional[str], info: ValidationInfo) -> Optional[str]:
        """Hold a mask column to a non-blank name of at most the service's 128 characters."""
        if value is not None and (not value.strip() or len(value) > MAX_MASK_FIELD_CHARS):
            raise ValueError(
                f"masks.{info.field_name} must name a row field, at most {MAX_MASK_FIELD_CHARS} characters"
            )
        if value in MASK_ROW_FIELDS:
            raise ValueError(
                f"masks.{info.field_name} {value!r} is a name the labeling output writes; rename that input field"
            )
        return value

    @field_validator("format")
    @classmethod
    def _format_known(cls, value: str) -> str:
        """Hold ``format`` to the job's value set."""
        if value not in MASK_FORMATS:
            raise ValueError(
                f"masks.format must be one of {', '.join(MASK_FORMATS)}, got {value!r}"
            )
        return value

    @field_validator("iou_threshold", mode="before")
    @classmethod
    def _iou_in_range(cls, value: Any) -> Any:
        """Hold ``iou_threshold`` to a number from 0.5 to 0.99 (a bool is not a number here)."""
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not MIN_MASK_IOU <= value <= MAX_MASK_IOU
        ):
            raise ValueError(
                f"masks.iou_threshold must be a number from {MIN_MASK_IOU} to {MAX_MASK_IOU}, got {value!r}"
            )
        return value

    @field_validator("max_pixels", "max_polygon_points")
    @classmethod
    def _cap_in_range(cls, value: Optional[int], info: ValidationInfo) -> Optional[int]:
        """Hold each cap to the job's range."""
        low, high = (
            (MIN_MASK_MAX_PIXELS, MAX_MASK_MAX_PIXELS)
            if info.field_name == "max_pixels"
            else (MIN_MASK_MAX_POINTS, MAX_MASK_MAX_POINTS)
        )
        if value is not None and not low <= value <= high:
            raise ValueError(
                f"masks.{info.field_name} must be a whole number from {low} to {high}, got {value}"
            )
        return value

    @field_validator("judge", "corrector")
    @classmethod
    def _method_known(cls, value: Optional[str], info: ValidationInfo) -> Optional[str]:
        """Hold ``judge`` and ``corrector`` to the methods the job ships."""
        allowed = MASK_JUDGES if info.field_name == "judge" else MASK_CORRECTORS
        if value is not None and value not in allowed:
            raise ValueError(
                f"masks.{info.field_name} must be one of {', '.join(allowed)}, got {value!r}"
            )
        return value

    @field_validator("class_view")
    @classmethod
    def _class_view_known(cls, value: Optional[str]) -> Optional[str]:
        """Hold ``class_view`` to the job's value set."""
        if value is not None and value not in MASK_CLASS_VIEWS:
            raise ValueError(
                f"masks.class_view must be one of {', '.join(MASK_CLASS_VIEWS)}, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _gold_differs(self) -> "Masks":
        """A gold row carries both the given and the true mask, in two fields."""
        if self.gold_field is not None and self.gold_field == self.field:
            raise ValueError("masks.gold_field must differ from masks.field")
        if self.class_hint_field is not None and self.class_hint_field in (
            self.field,
            self.gold_field,
        ):
            raise ValueError(
                "masks.class_hint_field must be its own field, not the mask field or the gold mask field"
            )
        if self.judge not in (None, "none") and self.gold_field is None:
            raise ValueError(
                f"masks.judge {self.judge!r} is fitted on the gold rows' true masks: it needs masks.gold_field"
            )
        if self.corrector in ("edit", "edit_safe") and (
            self.judge != "iou_predictor" or self.format == "polygon"
        ):
            raise ValueError(
                f"masks.corrector {self.corrector!r} needs masks.judge 'iou_predictor' and a png or rle format"
            )
        return self


# Config.Ner (opt-in, labeling.ner only; unset, {} or all false is the job as before): the
# container's NER_KEYS and defaults. The cross-package contract test compares them.
NER_KEYS = ("Offsets", "AllowOverlap", "MultiType")
NER_DEFAULT_OFFSETS = False
NER_DEFAULT_ALLOW_OVERLAP = True
NER_DEFAULT_MULTI_TYPE = False


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class Ner(_LabelingModel):
    """Entity positions and overlap for ``labeling.ner`` (``Config.Ner``), each switch off when unset.

    ``offsets=True`` gives each entity ``start`` and ``end``: Unicode code points into the
    one text field, ``end`` excluded, so ``text[start:end]`` is the entity text. The model
    copies the text; the job finds it in the row and writes the positions. A span it cannot
    place in one spot is dropped and counted, and when it would have shipped its row goes
    to review with its candidate positions. Spans are then voted and scored by type and exact
    positions. ``allow_overlap`` (only with ``offsets``, default true) lets spans nest or cross;
    false keeps no two shipped spans sharing a character. ``multi_type`` (default false) lets
    one span ship under two or more types. Each must be ``True`` or ``False``.
    """

    offsets: Optional[StrictBool] = None
    allow_overlap: Optional[StrictBool] = None
    multi_type: Optional[StrictBool] = None

    @model_validator(mode="after")
    def _overlap_needs_offsets(self) -> "Ner":
        """Overlap is defined by positions, so ``allow_overlap`` needs ``offsets=True``."""
        if self.allow_overlap is not None and self.offsets is not True:
            raise ValueError(
                "ner.allow_overlap needs ner.offsets=True: overlap is defined by entity positions"
            )
        return self


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class Reruns(_LabelingModel):
    """Correct the certificate for reruns on one evaluation data set (``Config.Scoring.Reruns``).

    Off when unset: a certificate then covers its own run only, and rerunning until
    one run certifies makes its bound too high. With ``max_attempts`` N, the service
    numbers the runs on the same ``evaluation_data`` (its label field and S3 URI or
    DataSet ARN; not the spec, models or target) and each run certifies at alpha
    0.05 / N, so the N runs together keep the 0.95 level. A run past N certifies
    nothing (``StatusReason`` ``rerun_budget_spent``), and every run on that data
    must declare the same N. The run number (``Attempt``) is written by the
    service, never by the caller. A copy of the gold rows at another location
    starts a new count, and runs made with ``reruns`` unset are not counted. The
    correction holds only for runs whose changes did not use this gold set's
    per-row results (its errors or report rows). Needs a task that certifies,
    ``evaluation_data``, ``routing`` and a ``scoring`` target.
    """

    max_attempts: StrictInt

    @field_validator("max_attempts")
    @classmethod
    def _attempts_in_range(cls, value: int) -> int:
        """Hold ``max_attempts`` to the service's 1 to 20 range."""
        if not MIN_RERUN_ATTEMPTS <= value <= MAX_RERUN_ATTEMPTS:
            raise ValueError(
                f"scoring.reruns.max_attempts must be from {MIN_RERUN_ATTEMPTS} to "
                f"{MAX_RERUN_ATTEMPTS}, got {value}"
            )
        return value


class Scoring(_LabelingModel):
    """The accuracy to certify on accepted rows (``Config.Scoring``).

    Applies to the gold-scored tasks. The service enforces the accepted range;
    the SDK only carries the value. ``reruns`` (opt-in, off when unset) corrects
    the certificate for reruns on the same evaluation data (:class:`Reruns`).
    ``subgroup_field`` (opt-in, off when unset) names a gold-row field (a site, a
    scanner): the job summary's ``Subgroups`` block then gives the held-out and
    kept-row accuracy per value, with counts, and warns when a subgroup of 20 or
    more gold rows is under the target by more than its own bound width. A report
    only: the certificate does not change. Needs ``evaluation_data``, and must not
    be the evaluation data's ``label_field``, a text field or the image field.
    ``prior_tries`` (opt-in, off when unset) is the number of scored looks already taken
    at these evaluation rows, 1 to 10,000: the cutoff is then picked at alpha /
    (prior_tries x grid size). It cannot be set beside ``reruns``, which corrects the
    same alpha. ``cutoff_quantiles`` (opt-in, off when unset) is 1 to 10 distinct
    coverage fractions, each from 0.05 to 1.0, whose gold confidences form the cutoff
    grid. Both need a run that certifies, like ``reruns``. ``per_class_check`` (opt-in,
    off when unset; ``True``, ``False`` or ``"QueueMix"``, which also bounds each class's
    precision at the queue's class mix, for gold rows drawn with another mix than the
    queue's): after a met certificate, each called class must clear the target on its own
    accepted gold rows, and the accepted rows of a class that does not are sent to review. Classification only, with
    ``evaluation_data``; refused beside ``image_embedding.group_field`` and ``masks``,
    whose certificate is group-aware while the per-class bound is not.
    """

    target: float
    reruns: Optional[Reruns] = None
    subgroup_field: Optional[StrictStr] = None
    prior_tries: Optional[StrictInt] = None
    cutoff_quantiles: Optional[List[Union[StrictInt, StrictFloat]]] = None
    per_class_check: Optional[Union[StrictBool, Literal["QueueMix"]]] = None

    @field_validator("prior_tries")
    @classmethod
    def _prior_tries_in_range(cls, value: Optional[int]) -> Optional[int]:
        """Hold ``prior_tries`` to the service's 1 to 10,000 range."""
        if value is not None and not 1 <= value <= MAX_PRIOR_TRIES:
            raise ValueError(
                f"scoring.prior_tries must be a whole number from 1 to {MAX_PRIOR_TRIES}, got {value}"
            )
        return value

    @field_validator("cutoff_quantiles")
    @classmethod
    def _cutoff_quantiles_in_range(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        """Hold ``cutoff_quantiles`` to the service's 1 to 10 distinct fractions from 0.05 to 1.0."""
        if value is not None and (
            not 1 <= len(value) <= MAX_CUTOFF_QUANTILES
            or len(set(value)) != len(value)
            or not all(MIN_CUTOFF_QUANTILE <= q <= 1.0 for q in value)
        ):
            raise ValueError(
                f"scoring.cutoff_quantiles must be a list of 1 to {MAX_CUTOFF_QUANTILES} distinct numbers "
                f"from {MIN_CUTOFF_QUANTILE} to 1.0, got {value}"
            )
        return value

    @model_validator(mode="after")
    def _prior_tries_beside_reruns(self) -> "Scoring":
        """``prior_tries`` and ``reruns`` correct the same alpha; the service refuses both."""
        if self.prior_tries is not None and self.reruns is not None:
            raise ValueError(
                "scoring.prior_tries and scoring.reruns both correct the certificate for repeated runs; set one"
            )
        return self

    @field_validator("subgroup_field")
    @classmethod
    def _subgroup_field_named(cls, value: Optional[str]) -> Optional[str]:
        """Hold ``subgroup_field`` to a non-blank name of at most the service's 256 characters."""
        if value is not None and (not value.strip() or len(value) > MAX_SUBGROUP_FIELD_CHARS):
            raise ValueError(
                "scoring.subgroup_field must name the gold-row field that holds each row's "
                f"subgroup (for example a site or scanner), at most {MAX_SUBGROUP_FIELD_CHARS} characters"
            )
        return value


#: ``Config.Routing.Split`` values (the container's labeling.review_split.SPLIT_MODES).
ROUTING_SPLIT_MODES = ("ConflictFirst",)
#: ``Config.Routing.SplitTemplate`` values (the container's labeling.review_templates.TEMPLATES).
#: ``EntityForm`` and ``EntityLayers`` are Ground Truth pages for the NER review manifests;
#: ``LabelStudio`` writes Label Studio import files instead, for NER or text classification
#: (the service refuses it when ``ImageField`` is set).
ROUTING_SPLIT_TEMPLATES = ("EntityForm", "EntityLayers", "LabelStudio")
#: The task types each ``SplitTemplate`` value takes (the container's labeling.config rule).
ROUTING_SPLIT_TEMPLATE_TASKS = {
    "EntityForm": ("labeling.ner",),
    "EntityLayers": ("labeling.ner",),
    "LabelStudio": ("labeling.ner", "labeling.classification"),
}


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class ReviewContradictedLabels(_LabelingModel):
    """``Config.Routing.ReviewContradictedLabels``: send a row to review when the job's gold rows contradict its label.

    When the gold rows the jury called L mostly carry one other label (that label holds at least ``share`` of
    them and at least ``min_rows``), a new call of L is not trusted. A label with fewer than ``min_calls`` gold
    calls is not trusted either. The rule never changes a label. ``share`` is above 0 and at most 1 (the container's
    default 0.25), ``min_rows`` 1 to 1000 (5), ``min_calls`` 0 to 10000 (10), ``folds`` 2 to 20 (5). Unset keys
    take the container's defaults. Classification with ``evaluation_data`` and a scoring target only.
    """

    share: Optional[Union[StrictInt, StrictFloat]] = None
    min_rows: Optional[StrictInt] = None
    min_calls: Optional[StrictInt] = None
    folds: Optional[StrictInt] = None

    @model_validator(mode="after")
    def _ranges(self) -> "ReviewContradictedLabels":
        """Hold each key to the container's range."""
        if self.share is not None and not 0 < self.share <= 1:
            raise ValueError(f"share must be above 0 and at most 1, got {self.share}")
        for name, (low, high) in (
            ("min_rows", (1, 1000)),
            ("min_calls", (0, 10000)),
            ("folds", (2, 20)),
        ):
            value = getattr(self, name)
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} must be a whole number from {low} to {high}, got {value}")
        return self


#: Why ``Config.Routing.ConfirmOrder`` is refused: the service does not take the key.
ROUTING_CONFIRM_ORDER_REFUSED = (
    "Routing.ConfirmOrder is not supported: CreateJob refuses the key, so the SDK does not send it"
)
#: Why ``SplitTemplate`` ``LabelStudio`` is refused on an image job (the service's rule).
ROUTING_LABEL_STUDIO_IMAGE_REFUSED = (
    "Routing.SplitTemplate LabelStudio works on NER and text classification only; CreateJob "
    "refuses it when ImageField is set"
)


class Routing(_LabelingModel):
    """Where rows that miss the bar are sent for human review (``Config.Routing``).

    ``review_dataset_name`` is registered as a second DataSet beside the labeled
    one, so it must differ from the labeled DataSet's name.
    """

    review_dataset_name: str
    #: ``Split`` (opt-in, default off): ``"ConflictFirst"`` also writes two review manifests
    #: (rows to settle, rows to confirm) under ``labeling/review_split/``; routing is unchanged.
    split: Optional[str] = None
    #: ``HumanVerify`` (opt-in, default off, needs ``split``): the job accepts no queue row; every one goes to a
    #: review manifest for a person to verify.
    human_verify: Optional[bool] = None
    #: ``SplitTemplate`` (opt-in, default off, needs ``split``): ``EntityForm`` or ``EntityLayers``, the
    #: Ground Truth page of the NER review manifests, or ``LabelStudio`` (NER or text classification, no
    #: ``ImageField``), which also writes a Label Studio import file per review manifest.
    split_template: Optional[str] = None
    #: ``ReviewContradictedLabels`` (opt-in, default off): see :class:`ReviewContradictedLabels`.
    review_contradicted_labels: Optional[ReviewContradictedLabels] = None

    @field_validator("split_template")
    @classmethod
    def _check_split_template(cls, value):
        if value is not None and value not in ROUTING_SPLIT_TEMPLATES:
            raise ValueError(
                f"split_template must be one of {list(ROUTING_SPLIT_TEMPLATES)}, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _check_split_template_needs_split(self):
        if self.split_template is not None and self.split is None:
            raise ValueError("split_template needs split: it is the page for the review manifests")
        return self

    @model_validator(mode="before")
    @classmethod
    def _refuse_confirm_order(cls, data):
        if isinstance(data, dict) and ("ConfirmOrder" in data or "confirm_order" in data):
            raise ValueError(ROUTING_CONFIRM_ORDER_REFUSED)
        return data

    @model_validator(mode="after")
    def _check_human_verify(self):
        if self.human_verify and self.split is None:
            raise ValueError(
                "human_verify needs split: the review manifests are how rows reach the people who verify them"
            )
        return self

    @field_validator("split")
    @classmethod
    def _check_split(cls, value):
        if value is not None and value not in ROUTING_SPLIT_MODES:
            raise ValueError(f"split must be one of {list(ROUTING_SPLIT_MODES)}, got {value!r}")
        return value


#: Why ``TargetTokensPerMinute`` is refused on ``Config.Scoring.Graders[]``.
GRADER_TPM_REFUSED = (
    "Scoring.Graders[] takes ModelId and ReasoningEffort only: the service does not accept "
    "TargetTokensPerMinute on a grader (CreateJob refuses it), so the SDK refuses it before sending"
)


class Grader(_LabelingModel):
    """One summarization grader model (``Config.Scoring.Graders[]``).

    A model id plus an optional reasoning-effort hint. The service enforces the
    grader count, the ``ReasoningEffort`` values, and that no grader is the model
    writing the summaries.

    ``target_tokens_per_minute`` is deprecated. Released versions had it, so a
    ``Grader`` that sets it still builds. The service does not accept
    ``TargetTokensPerMinute`` on a grader, so the field is never serialized, and a
    request that sets it is refused before anything is sent, as ``CreateJob``
    refused it before.
    """

    model_id: str
    target_tokens_per_minute: Optional[int] = Field(default=None, exclude=True)
    reasoning_effort: Optional[str] = None


class JudgeModel(_LabelingModel):
    """One judge model (``Config.Confidence.Models[]``, ``Config.Review.JudgeModels[]``).

    A model id plus an optional reasoning-effort hint. The service enforces the
    allow-list, the ``ReasoningEffort`` values, and the per-field count.
    """

    model_id: str
    reasoning_effort: Optional[str] = None


class Confidence(_LabelingModel):
    """How a classification (or detection) job scores its confidence (``Config.Confidence``).

    Opt-in; absent means the job's default agreement vote. ``method`` is one of
    the service's ``agreement`` / ``stated`` / ``verbalized``. ``estimator``
    (``judge`` or ``panel``) scores each row with the judge ``models``;
    ``recalibration`` names a map fitted on the gold rows; ``floor_bypass`` lifts
    the agreement floor. The service enforces the value sets, the judge count,
    and that a judge does not grade its own labels.
    :class:`ClassificationLabelingOptions` accepts it, and
    :class:`DetectionLabelingOptions` accepts ``method="stated"`` alone.
    """

    method: str
    estimator: Optional[str] = None
    models: Optional[List[JudgeModel]] = None
    recalibration: Optional[str] = None
    floor_bypass: Optional[bool] = None

    @model_validator(mode="after")
    def _judges_need_an_estimator(self) -> "Confidence":
        """``models`` are the estimator's judges, so they mean nothing without one."""
        if self.models and not self.estimator:
            raise ValueError("Confidence.models are the judges of an estimator; set estimator too")
        return self


class Optimizer(_LabelingModel):
    """Run the spec search inside a refine-round job (``Config.Optimizer``).

    Opt-in; absent means the job labels with the spec it was given. ``mode`` is
    the service's ``protegi``. The service enforces the value sets and that an
    optimizer is not combined with ``Routing``. Only
    :class:`ClassificationLabelingOptions` accepts it.
    """

    mode: str
    teacher_model: Optional[JudgeModel] = None
    seed: Optional[int] = None
    parser: Optional[str] = None
    elicitation: Optional[str] = None


class Review(_LabelingModel):
    """Make the job a review-only run over labeled seed rows (``Config.Review``).

    Opt-in. With ``Review`` set the job labels nothing and registers no DataSet:
    it checks the seed's labels against the spec and writes its findings under
    ``review/`` in the job's output. ``scope`` is ``seed`` (default) or
    ``golden``; ``predictions_s3_uris`` are up to four earlier prediction files;
    ``rules_s3_uri`` is a keyword-rules file; ``judge_models`` (at most one),
    ``judge_scope``, ``max_judge_rows`` and ``estimate_only`` control the
    optional guideline judge. The service enforces the bounds and value sets.
    Only :class:`ClassificationLabelingOptions` accepts it, and a review job
    takes no ``demos``, ``routing``, ``evaluation_data``, ``scoring``,
    ``confidence`` or ``optimizer``.
    """

    label_field: Optional[str] = None
    scope: Optional[str] = None
    predictions_s3_uris: Optional[List[str]] = None
    rules_s3_uri: Optional[str] = None
    judge_models: Optional[List[JudgeModel]] = None
    judge_scope: Optional[str] = None
    max_judge_rows: Optional[int] = None
    estimate_only: Optional[bool] = None


def _check_image_features(options: "LabelingOptions") -> None:
    """Rules every image-feature option shares: each needs ``image_field``.

    ``image_quality``, ``image_embedding``, ``trained_vote`` and
    ``demos.image_retrieval`` read the row's image; ``image_quality.gate="learned"``
    fits its range on the gold images, so it also needs ``evaluation_data``.
    """
    set_names = [
        n
        for n in ("image_quality", "image_embedding", "trained_vote", "masks")
        if getattr(options, n, None) is not None
    ]
    if options.demos is not None and options.demos.image_retrieval is not None:
        set_names.append("demos.image_retrieval")
    if set_names and options.image_field is None:
        raise ValueError(f"{', '.join(set_names)} need image_field: they read the row's image")
    quality = getattr(options, "image_quality", None)
    if quality is not None and quality.gate == "learned" and options.evaluation_data is None:
        raise ValueError(
            "image_quality.gate 'learned' needs evaluation_data: its range is fitted on the "
            "gold images"
        )


class LabelingOptions(_LabelingModel):
    """Base class for the per-task labeling options.

    Carries what every labeling task takes: the text columns to label, optional
    demonstrations, and optional review routing. Subclasses set ``TYPE`` to their
    ``labeling.*`` string and add the fields that task accepts.

    Exported so callers can annotate or type-check against the family —
    ``DatasetJobConfig.dataset_options`` is declared as this type — but it is not
    constructible itself: a task has to say which ``labeling.*`` it is, so
    instantiating the base raises rather than deferring the failure to
    serialization. Instantiate a task subclass, such as
    :class:`ClassificationLabelingOptions`.
    """

    TYPE: ClassVar[str] = ""

    # image_field comes first so text_fields can read it (pydantic validates in field order).
    image_field: Optional[ImageField] = None
    text_fields: List[str]
    demos: Optional[Demos] = None
    routing: Optional[Routing] = None

    @model_validator(mode="before")
    @classmethod
    def _image_only_needs_no_text_fields(cls, data: Any) -> Any:
        """With an image field, an omitted ``text_fields`` means none (an image-only task)."""
        if isinstance(data, dict) and (data.get("image_field") or data.get("ImageField")):
            if "text_fields" not in data and "TextFields" not in data:
                return {**data, "text_fields": []}
        return data

    @field_validator("text_fields")
    @classmethod
    def _text_fields_unless_image(cls, value: List[str], info: ValidationInfo) -> List[str]:
        """Require one name, except when ``image_field`` is set (text is then optional)."""
        if not value and info.data.get("image_field") is None:
            raise ValueError("text_fields needs at least one name unless image_field is set")
        return value

    @model_validator(mode="after")
    def _image_input_rules(self) -> "LabelingOptions":
        """Image input is classification-only here, and its column is not also a text column."""
        if (
            self.demos is not None
            and self.demos.image_retrieval is not None
            and self.TYPE != "labeling.classification"
        ):
            raise ValueError("demos.image_retrieval is supported for labeling.classification only")
        if self.image_field is None:
            return self
        if self.TYPE and self.TYPE not in IMAGE_TASK_TYPES:
            raise ValueError(f"image_field is supported for {' and '.join(IMAGE_TASK_TYPES)} only")
        if self.image_field.field in self.text_fields:
            raise ValueError("image_field.field must not also be a text_fields entry")
        return self

    @model_validator(mode="after")
    def _reject_the_base_class(self) -> "LabelingOptions":
        """Refuse to build a class that names no labeling ``TYPE``."""
        if not self.TYPE:
            raise ValueError(
                f"{type(self).__name__} names no labeling Type and cannot be used on its own. "
                "Use a task class such as ClassificationLabelingOptions, NerLabelingOptions, "
                "QaLabelingOptions, OrdinalLabelingOptions, LlmJudgeLabelingOptions or "
                "SummarizationLabelingOptions."
            )
        return self

    @model_validator(mode="after")
    def _distinct_text_fields(self) -> "LabelingOptions":
        """Reject a repeated column name in ``text_fields``."""
        if len(set(self.text_fields)) != len(self.text_fields):
            raise ValueError("text_fields must not name the same field twice")
        return self

    def to_dataset_options(self) -> Dict[str, Any]:
        """Serialize to the ``GenerationConfig.DatasetOptions`` value: ``{Type, Config}``.

        ``_reject_the_base_class`` already blocks this at construction; the guard
        stays for an instance built through ``model_construct``, which skips
        validation.
        """
        if not self.TYPE:
            raise TypeError(
                f"{type(self).__name__} has no labeling Type. Instantiate a task subclass "
                "(for example ClassificationLabelingOptions), not the base class."
            )
        return {"Type": self.TYPE, "Config": self._to_config()}

    def _to_config(self) -> Dict[str, Any]:
        """Build the ``Config`` object: PascalCase keys, unset fields omitted."""
        return self.model_dump(by_alias=True, exclude_none=True)


class _ScoredLabelingOptions(LabelingOptions):
    """Base for the tasks scored against gold labels.

    Every task except summarization produces a label that can be compared to a
    known answer, so these accept held-out ``evaluation_data`` and a ``scoring``
    target.
    """

    evaluation_data: Optional[EvaluationData] = None
    scoring: Optional[Scoring] = None

    @model_validator(mode="after")
    def _subgroup_field_needs_gold(self) -> "_ScoredLabelingOptions":
        """``scoring.subgroup_field`` reports accuracy on the gold rows, which carry the field."""
        if self.scoring is None or self.scoring.subgroup_field is None:
            return self
        if self.evaluation_data is None:
            raise ValueError(
                "scoring.subgroup_field reports accuracy on the gold rows, so it needs evaluation_data"
            )
        if self.scoring.subgroup_field == self.evaluation_data.label_field:
            raise ValueError(
                "scoring.subgroup_field is the evaluation data's label_field; name a field of its own"
            )
        image = self.image_field.field if self.image_field is not None else None
        if self.scoring.subgroup_field in list(self.text_fields) + [image]:
            raise ValueError(
                "scoring.subgroup_field is a text field or the image field: its values are row "
                "content; name a field such as a site or scanner id"
            )
        return self

    @model_validator(mode="after")
    def _reruns_need_a_certifying_run(self) -> "_ScoredLabelingOptions":
        """``scoring.reruns`` corrects a certificate, so the run must be one that certifies."""
        if self.scoring is None or self.scoring.reruns is None:
            return self
        if self.TYPE not in RERUNS_TASKS or self.evaluation_data is None or self.routing is None:
            raise ValueError(
                "scoring.reruns corrects a certificate, so it needs one of "
                f"{', '.join(RERUNS_TASKS)} with evaluation_data, routing and a scoring target"
            )
        return self

    @model_validator(mode="after")
    def _routing_options_need_their_task(self) -> "_ScoredLabelingOptions":
        """``routing.split_template`` takes the task types of ``ROUTING_SPLIT_TEMPLATE_TASKS``.

        ``LabelStudio`` also refuses ``image_field``, as the service does.
        ``review_contradicted_labels`` reads classification gold rows.
        """
        routing = self.routing
        if routing is None:
            return self
        template = routing.split_template
        if template is not None and self.TYPE not in ROUTING_SPLIT_TEMPLATE_TASKS[template]:
            raise ValueError(
                f"routing.split_template {template!r} works on {', '.join(ROUTING_SPLIT_TEMPLATE_TASKS[template])} "
                "(EntityForm and EntityLayers are pages for NER review manifests; LabelStudio also takes "
                f"classification); this job's type is {self.TYPE}"
            )
        if template == "LabelStudio" and getattr(self, "image_field", None) is not None:
            raise ValueError(ROUTING_LABEL_STUDIO_IMAGE_REFUSED)
        if routing.review_contradicted_labels is not None and (
            self.TYPE != "labeling.classification"
            or self.evaluation_data is None
            or self.scoring is None
        ):
            raise ValueError(
                "routing.review_contradicted_labels reads the gold rows' labels against the jury's calls, so it needs "
                "labeling.classification with evaluation_data and a scoring target"
            )
        return self

    @model_validator(mode="after")
    def _per_class_check_needs_classes(self) -> "_ScoredLabelingOptions":
        """``scoring.per_class_check`` checks each class on the gold rows (the container's rule)."""
        if self.scoring is None or not self.scoring.per_class_check:
            return self
        if self.TYPE != "labeling.classification":
            raise ValueError(
                "scoring.per_class_check checks each class of a classification job; "
                f"this job's type is {self.TYPE}"
            )
        if self.evaluation_data is None:
            raise ValueError(
                "scoring.per_class_check checks each class against the target on the gold rows, "
                "so it needs evaluation_data"
            )
        embedding = getattr(self, "image_embedding", None)
        if (embedding is not None and embedding.group_field is not None) or getattr(
            self, "masks", None
        ) is not None:
            raise ValueError(
                "scoring.per_class_check cannot be combined with image_embedding.group_field or "
                "masks: their certificate is group-aware and the per-class bound is not"
            )
        return self

    @model_validator(mode="after")
    def _cutoff_options_need_a_certifying_run(self) -> "_ScoredLabelingOptions":
        """``scoring.prior_tries`` and ``cutoff_quantiles`` pick a certificate's cutoff, so the run must certify."""
        if self.scoring is None:
            return self
        names = [
            n for n in ("prior_tries", "cutoff_quantiles") if getattr(self.scoring, n) is not None
        ]
        if names and (
            self.TYPE not in RERUNS_TASKS or self.evaluation_data is None or self.routing is None
        ):
            raise ValueError(
                f"scoring.{' and scoring.'.join(names)} set how the certificate's cutoff is picked, so it needs one of "
                f"{', '.join(RERUNS_TASKS)} with evaluation_data, routing and a scoring target"
            )
        return self


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class SourceAgreement(_LabelingModel):
    """``Config.SourceAgreement`` (opt-in, default off): review an accepted image row.

    The row goes to review when its nearest gold images disagree.

    An accepted row whose nearest same-call gold rows carry another gold label goes to review. ``neighbours``
    is 1 to 5 distinct whole numbers from 1 to 200 (container default 10, 20, 40), ``min_share`` a number above 0
    and at most 1 (0.70), ``min_precision`` above 0 and below 1 (0.955). Needs ``image_field``,
    ``evaluation_data``, ``routing`` and a scoring target.
    """

    neighbours: Optional[List[StrictInt]] = None
    min_share: Optional[Union[StrictInt, StrictFloat]] = None
    min_precision: Optional[Union[StrictInt, StrictFloat]] = None

    @model_validator(mode="after")
    def _ranges(self) -> "SourceAgreement":
        """Hold each key to the container's range."""
        ks = self.neighbours
        if ks is not None and (
            not 1 <= len(ks) <= 5
            or len(set(ks)) != len(ks)
            # pylint: disable-next=not-an-iterable  # Optional[List], guarded above
            or any(not 1 <= k <= 200 for k in ks)
        ):
            raise ValueError(
                f"neighbours must be 1 to 5 distinct whole numbers from 1 to 200, got {ks}"
            )
        if self.min_share is not None and not 0 < self.min_share <= 1:
            raise ValueError(f"min_share must be above 0 and at most 1, got {self.min_share}")
        if self.min_precision is not None and not 0 < self.min_precision < 1:
            raise ValueError(f"min_precision must be above 0 and below 1, got {self.min_precision}")
        return self


class ClassificationLabelingOptions(_ScoredLabelingOptions):
    """Assign each row one label from the spec's set (``labeling.classification``).

    Classification is the one task that also takes the opt-in ``confidence``,
    ``optimizer`` and ``review`` options; each is off when unset. A ``review``
    turns the job into a review-only run that labels nothing, so it excludes
    every option that shapes a labeling run.
    """

    TYPE: ClassVar[str] = "labeling.classification"

    confidence: Optional[Confidence] = None
    optimizer: Optional[Optimizer] = None
    review: Optional[Review] = None

    image_quality: Optional[ImageQuality] = None
    image_embedding: Optional[ImageEmbedding] = None
    trained_vote: Optional[TrainedVote] = None
    masks: Optional[Masks] = None
    source_agreement: Optional[SourceAgreement] = None

    @model_validator(mode="after")
    def _source_agreement_needs_images(self) -> "ClassificationLabelingOptions":
        """The container's rule: it compares image embeddings of gold rows and only sends accepted rows to review."""
        if self.source_agreement is not None and (
            self.image_field is None
            or self.evaluation_data is None
            or self.routing is None
            or self.scoring is None
        ):
            raise ValueError(
                "source_agreement needs image_field, evaluation_data, routing and a scoring target"
            )
        return self

    @model_validator(mode="after")
    def _image_input_refusals(self) -> "ClassificationLabelingOptions":
        """Refuse the options whose calls would not carry the image (the container's list)."""
        _check_image_features(self)
        if self.image_field is None:
            return self
        clashing = ["review"] if self.review is not None else []
        if self.confidence is not None and self.confidence.estimator is not None:
            clashing.append("confidence.estimator")
        if clashing:
            raise ValueError(
                "image_field cannot be combined with "
                + ", ".join(clashing)
                + ": those calls do not carry the image"
            )
        if (
            self.evaluation_data is not None
            and self.evaluation_data.label_field == self.image_field.field
        ):
            raise ValueError("evaluation_data.label_field must not be the image_field column")
        if self.masks is not None:
            self._check_masks()
        return self

    def _check_masks(self) -> None:
        """``masks`` rules the job holds: its own columns, no review or optimizer, gold on the gold rows."""
        clashing = [n for n in ("review", "optimizer") if getattr(self, n) is not None]
        if clashing:
            raise ValueError(f"masks cannot be combined with {', '.join(clashing)}")
        columns = list(self.text_fields) + [self.image_field.field]
        for name, value in (
            ("field", self.masks.field),
            ("gold_field", self.masks.gold_field),
            ("class_hint_field", self.masks.class_hint_field),
        ):
            if value in columns:
                raise ValueError(
                    f"masks.{name} is also the image field or a text field; a mask is its own field"
                )
        label_field = self.evaluation_data.label_field if self.evaluation_data is not None else None
        if label_field is not None and self.masks.field == label_field:
            raise ValueError("masks.field must differ from the evaluation data's label_field")
        if label_field is not None and self.masks.class_hint_field == label_field:
            raise ValueError(
                "masks.class_hint_field must differ from the evaluation data's label_field"
            )
        if self.masks.class_view == "overlay":
            self._check_mask_overlay()
        if self.masks.gold_field is None:
            return
        if self.evaluation_data is None:
            raise ValueError(
                "masks.gold_field needs evaluation_data: the true masks are on the gold rows"
            )
        if self.masks.gold_field == self.evaluation_data.label_field:
            raise ValueError("masks.gold_field must differ from the evaluation data's label_field")

    def _check_mask_overlay(self) -> None:
        """``class_view="overlay"`` refuses the options whose calls send images without the mask."""
        demos, confidence = self.demos, self.confidence
        present = {
            "optimizer": self.optimizer is not None,
            "trained_vote": self.trained_vote is not None,
            "demos.image_retrieval": demos is not None and demos.image_retrieval is not None,
            "confidence.estimator": confidence is not None and confidence.estimator is not None,
        }
        clashing = [n for n in MASK_OVERLAY_REFUSED if present[n]]
        if clashing:
            raise ValueError(
                f"masks.class_view 'overlay' cannot be combined with {', '.join(clashing)}: "
                "those calls send images without the mask"
            )

    @model_validator(mode="after")
    def _gold_trained_features(self) -> "ClassificationLabelingOptions":
        """The trained vote and example picking read gold labels and image embeddings."""
        retrieval = self.demos is not None and self.demos.image_retrieval is not None
        users = [
            n
            for n, on in (
                ("trained_vote", self.trained_vote is not None),
                ("demos.image_retrieval", retrieval),
            )
            if on
        ]
        if self.image_embedding is not None and not users:
            # The shift check reads the embeddings too (unset means Withhold), on any image
            # classification job; shift_check Off alone skips that check (the container's rule).
            emb = self.image_embedding
            off_alone = (
                emb.shift_check == "Off" and emb.model_id is None and emb.group_field is None
            )
            if self.image_field is None or (emb.shift_check == "Off" and not off_alone):
                raise ValueError(
                    "image_embedding is read only by trained_vote, demos.image_retrieval and the "
                    "shift check (image_field set, shift_check not Off, or shift_check Off "
                    "alone to skip it); set one of them or drop image_embedding"
                )
        if (
            self.image_embedding is not None
            and self.image_embedding.kept_sample is not None
            and (self.routing is None or self.scoring is None)
        ):
            raise ValueError(
                "image_embedding.kept_sample checks the kept rows of a certificate, so it "
                "needs routing and a scoring target"
            )
        if not users:
            return self
        if self.optimizer is not None:
            raise ValueError(
                f"{' and '.join(users)} cannot be combined with optimizer: the spec search "
                "scores specs on rows these features would also train or pick from"
            )
        if self.evaluation_data is None:
            raise ValueError(f"{' and '.join(users)} need evaluation_data: they use the gold rows")
        if self.trained_vote is not None:
            if self.confidence is not None:
                raise ValueError(
                    "trained_vote sets the confidence itself, so it takes no confidence option"
                )
            if self.routing is None or self.scoring is None:
                raise ValueError(
                    "trained_vote needs routing and a scoring target: its purpose is a "
                    "certified share of a corpus run"
                )
            columns = (
                ("text_fields", self.text_fields),
                ("image_field.field", [self.image_field.field]),
                ("evaluation_data.label_field", [self.evaluation_data.label_field]),
                (
                    "image_embedding.group_field",
                    [self.image_embedding.group_field] if self.image_embedding else [],
                ),
            )
            for where, names in columns:
                taken = [n for n in names if n in TRAINED_VOTE_ROW_FIELDS]
                if taken:
                    raise ValueError(
                        f"{where} {', '.join(taken)}: a trained_vote job writes that row "
                        "field itself; rename the input column"
                    )
        group = self.image_embedding.group_field if self.image_embedding else None
        if group is not None and (
            group in self.text_fields
            or group == self.image_field.field
            or group == self.evaluation_data.label_field
        ):
            raise ValueError(
                "image_embedding.group_field must not be a text_fields entry, the image_field "
                "column or evaluation_data.label_field"
            )
        return self

    @model_validator(mode="after")
    def _review_stands_alone(self) -> "ClassificationLabelingOptions":
        """A review job labels nothing, so it refuses the fields that shape a labeling run."""
        if self.review is None:
            return self
        clashing = [
            name
            for name in (
                "demos",
                "routing",
                "evaluation_data",
                "scoring",
                "confidence",
                "optimizer",
            )
            if getattr(self, name) is not None
        ]
        if clashing:
            raise ValueError(
                "review makes the job a review-only run that labels nothing, so it takes none of "
                + ", ".join(clashing)
                + "; drop them or drop review"
            )
        return self


class NerLabelingOptions(_ScoredLabelingOptions):
    """Extract named entity spans from each row (``labeling.ner``).

    The opt-in ``ner=Ner(offsets=True)`` adds each entity's position (see :class:`Ner`).
    """

    TYPE: ClassVar[str] = "labeling.ner"

    ner: Optional[Ner] = None

    @model_validator(mode="after")
    def _offsets_need_one_text_field(self) -> "NerLabelingOptions":
        """Positions index one field's text, so ``ner.offsets`` needs exactly one text field."""
        if self.ner is not None and self.ner.offsets and len(self.text_fields) != 1:
            raise ValueError(
                "ner.offsets needs exactly one text_fields entry: positions index that field's "
                f"text, got {len(self.text_fields)}"
            )
        return self


class QaLabelingOptions(_ScoredLabelingOptions):
    """Answer the spec's question about each row (``labeling.qa``)."""

    TYPE: ClassVar[str] = "labeling.qa"


class OrdinalLabelingOptions(_ScoredLabelingOptions):
    """Score each row on an ordered scale (``labeling.ordinal``)."""

    TYPE: ClassVar[str] = "labeling.ordinal"


class LlmJudgeLabelingOptions(_ScoredLabelingOptions):
    """Judge each row against the spec's rubric (``labeling.llm_judge``)."""

    TYPE: ClassVar[str] = "labeling.llm_judge"


class SummarizationLabelingOptions(LabelingOptions):
    """Summarize each row, graded rather than compared to gold (``labeling.summarization``).

    A summary has no single right answer, so this task takes neither
    ``evaluation_data`` nor a ``Target``: ``graders`` judge each summary against
    its own source text. The graders serialize under ``Scoring``, where the
    container reads them.
    """

    TYPE: ClassVar[str] = "labeling.summarization"

    graders: List[Grader] = Field(min_length=1)

    def _to_config(self) -> Dict[str, Any]:
        """Move ``Graders`` under ``Scoring``, the shape the container reads.

        ``graders`` is required, so a validated instance always carries it. The
        check covers an instance built through ``model_construct``, which skips
        validation, so that path reports what is missing instead of a ``KeyError``
        from the move.
        """
        graders = getattr(self, "graders", None) or []
        if any(getattr(g, "target_tokens_per_minute", None) is not None for g in graders):
            raise ValueError(GRADER_TPM_REFUSED)
        config = super()._to_config()
        graders = config.pop("Graders", None)
        if not graders:
            raise ValueError(
                f"{type(self).__name__} has no graders, so there is nothing to grade "
                "summaries against. Pass at least one Grader."
            )
        config["Scoring"] = {"Graders": graders}
        return config


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
class DetectionLabelingOptions(_ScoredLabelingOptions):
    """Find every object of the spec's classes in an image, with boxes (``labeling.detection``).

    The input is the image, so ``image_field`` is required. Detection takes no
    ``optimizer`` or ``review``. By default its confidence is the jury's agreement on the
    boxes. The opt-in ``confidence=Confidence(method="stated")`` labels with one model
    instead: the model states a confidence for each box, the image's confidence is the
    lowest of them, and the cutoff is set on the gold images. ``detection.match_iou`` sets
    how closely a box must overlap a gold box.
    """

    TYPE: ClassVar[str] = "labeling.detection"

    detection: Optional[Detection] = None
    confidence: Optional[Confidence] = None
    image_quality: Optional[ImageQuality] = None

    @model_validator(mode="after")
    def _image_quality_rules(self) -> "DetectionLabelingOptions":
        """The shared image-feature rules (detection takes ``image_quality`` only)."""
        _check_image_features(self)
        return self

    @model_validator(mode="after")
    def _stated_box_confidence_only(self) -> "DetectionLabelingOptions":
        """Detection takes ``Confidence(method="stated")`` and nothing else in it."""
        c = self.confidence
        if c is None:
            return self
        if c.method not in BOX_CONFIDENCE_METHODS or any(
            v is not None for v in (c.estimator, c.models, c.recalibration, c.floor_bypass)
        ):
            raise ValueError(
                "labeling.detection takes only confidence=Confidence(method='stated'): one "
                "model states a confidence for each box"
            )
        return self

    @model_validator(mode="after")
    def _needs_the_image(self) -> "DetectionLabelingOptions":
        """The image is the input, so name its column; gold must not be that column."""
        if self.image_field is None:
            raise ValueError("labeling.detection needs image_field: its input is the image")
        if (
            self.evaluation_data is not None
            and self.evaluation_data.label_field == self.image_field.field
        ):
            raise ValueError("evaluation_data.label_field must not be the image_field column")
        return self


__all__ = [
    "LabelingOptions",
    "ClassificationLabelingOptions",
    "DetectionLabelingOptions",
    "NerLabelingOptions",
    "QaLabelingOptions",
    "OrdinalLabelingOptions",
    "LlmJudgeLabelingOptions",
    "SummarizationLabelingOptions",
    "Demos",
    "Detection",
    "EvaluationData",
    "ImageEmbedding",
    "ImageField",
    "ImageQuality",
    "ImageRetrieval",
    "Grader",
    "Routing",
    "Scoring",
    "Confidence",
    "JudgeModel",
    "Optimizer",
    "Review",
    "Reruns",
    "TrainedVote",
    "Masks",
    "Ner",
]
