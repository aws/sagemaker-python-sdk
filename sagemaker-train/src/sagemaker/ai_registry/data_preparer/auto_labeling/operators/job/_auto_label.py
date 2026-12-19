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
"""One call that runs the whole auto-labeling flow without an agent.

:func:`auto_label` chains this package's own operators in their usual order: read the
rows, split the gold rows once (text: dev, val,
test, with near-copies kept in one split; images: all gold rows go to the job, which
cross-fits them), write a spec from the class list and the dev rows, check the data,
label the queue with a certificate target, and write the report. It adds no request key of
its own: every step is a call this package already makes. The paid calls, in order: for
image rows with ``group_near_copies`` (the default), one S3 ``GetObject`` and one Bedrock
``InvokeModel`` per distinct gold image; for text rows with ``induce_rules`` (the default),
one Bedrock ``Converse`` call for the rules; with ``check_val``, one labeling job on val;
then one labeling job on the queue. The arguments and option names are checked before the
first of them.

shortcut: no human edit between spec versions; the spec is the class list plus rules the
model induces from dev, and the val round only reports (``check_val``). Upgrade to
:func:`tune_labeling_spec` when a person will edit the spec.
"""

from __future__ import absolute_import

import json
import os
import random
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from sagemaker.ai_registry.data_preparer._operator_result import OperatorResult
from sagemaker.ai_registry.data_preparer.auto_labeling.shapes import (
    EXPERIMENTAL_NOTE,
    EXPERIMENTAL_SINCE,
)
from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

DEFAULT_SPLIT_FRACTIONS = (0.3, 0.2, 0.5)  # dev, val, test of the gold rows
MIN_GOLD_PER_CLASS = 5
MIN_SHIFT_ROWS = 100  # rows a side the container's shift check needs to clear a certificate
# Options that say where and how a job runs, not what it does: the val round takes them too,
# so its uploads and its job use the caller's key, network and limits.
JOB_OPTIONS = ("kms_key_id", "vpc_config", "hub_name", "submit_max_wait")


class AutoLabelResult(OperatorResult):
    """What :func:`auto_label` left in ``project_dir``.

    ``certified`` is the job's own certificate on the held-out gold; ``accuracy`` and
    ``lower_bound_95`` are its figures. ``kept_accuracy``, ``kept_lower_bound_95`` and
    ``kept_rows`` are the same on the held-out gold rows the job would keep (accept), the
    accuracy a customer sees on kept rows. ``shift_check`` is the job's gold-versus-queue
    shift check (its summary block) and ``shift_check_passed`` is true when it ran on at
    least ``MIN_SHIFT_ROWS`` rows a side and did not flag; both are ``None`` for text rows,
    where the container has no shift check. ``review_dataset_arn`` is the queue rows the
    job did not keep. ``val`` is the optional val round's accuracy, report-only.
    """

    project_dir: str
    spec: str
    run_id: str
    row_counts: Dict[str, int]
    certified: Optional[bool] = None
    accuracy: Optional[float] = None
    lower_bound_95: Optional[float] = None
    dataset_arn: Optional[str] = None
    review_dataset_arn: Optional[str] = None
    kept_accuracy: Optional[float] = None
    kept_lower_bound_95: Optional[float] = None
    kept_rows: Optional[int] = None
    shift_check: Optional[Dict[str, Any]] = None
    shift_check_passed: Optional[bool] = None
    val: Optional[float] = None
    held_out_report: Optional[str] = None
    report_paths: List[str] = []
    summary: Dict[str, Any] = {}


GROUP_FIELD = "near_copy_group"
# S3 error codes after which no read can succeed (the embedding codes are gold_size's).
_S3_STOP_CODES = frozenset(
    {
        "AccessDenied",
        "AllAccessDisabled",
        "InvalidAccessKeyId",
        "NoSuchBucket",
        "SignatureDoesNotMatch",
    }
)


def near_copy_groups(
    rows: Sequence[Mapping[str, Any]],
    image_field: str,
    image_s3_prefix: str,
    region: str,
    *,
    read_image: Optional[Callable[[str], bytes]] = None,
    embed: Optional[Callable[[Any], Any]] = None,
    model_id: Optional[str] = None,
) -> Dict[str, str]:
    """Group gold images that are near copies, so the job keeps each group in one fold.

    Embeds each distinct image once (``model_id``, the job's default when ``None``) and joins files
    that are identical or at the job's near-copy cosine, the same rule the job uses
    (:func:`~..inspect.gold_size.row_groups`). Returns ``{row id: group}`` for every row
    whose images could be read and embedded; a row it could not embed is left out and so
    stays alone in its group.

    Raises:
        DataPreparerOperatorError: the embedding model is not offered in ``region``, the
            account cannot read the images or call the model
            (it stops at the first such error), or more than ``MAX_EMBED_FAILURE_SHARE`` of
            the rows have an image it could not read or embed, the share the job stops on.
    """
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import gold_size as gs

    model_id = model_id or gs.DEFAULT_EMBEDDING_MODEL
    if model_id not in gs.EMBEDDING_SPECS or (
        embed is None and model_id not in gs.EMBEDDING_MODELS.get(region, {})
    ):
        raise DataPreparerOperatorError(
            f"image embedding model {model_id} is not offered in {region}; offered: "
            f"{sorted(gs.EMBEDDING_MODELS.get(region, {})) or 'none'}. Pass "
            "group_near_copies=False, or a region that offers the model"
        )
    read_image = read_image or gs._default_reader(image_s3_prefix, region)
    embed = embed or gs._default_embedder(model_id, region)
    min_side = gs.EMBEDDING_SPECS[model_id][1]
    files = [gs._row_files(r, image_field) for r in rows]
    names = sorted({f for fs in files for f in fs})

    def one(name):
        try:
            data = read_image(name)
            return name, hashlib.sha256(data).hexdigest(), embed(gs.prepare_image(data, min_side))
        except Exception as error:  # noqa: BLE001 - an unreadable image costs its row only
            code = gs._error_code(error)
            if code in gs._STOP_CODES or code in _S3_STOP_CODES:
                raise DataPreparerOperatorError(
                    f"near-copy grouping cannot read the images or call {model_id} in {region} "
                    f"({code}); nothing was submitted"
                ) from None
            return name, None, None

    pool = ThreadPoolExecutor(8)
    try:
        results = list(pool.map(one, names))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # a stop error cancels the queued reads
    digests = {n: d for n, d, v in results if d is not None and v is not None}
    vectors = {d: v for n, d, v in results if d is not None and v is not None}
    usable = [i for i, fs in enumerate(files) if fs and all(f in digests for f in fs)]
    failed = sum(1 for fs in files if fs) - len(usable)
    if rows and failed > gs.MAX_EMBED_FAILURE_SHARE * len(rows):
        raise DataPreparerOperatorError(
            f"near-copy grouping could not read or embed an image of {failed} of {len(rows)} gold "
            f"rows (over {gs.MAX_EMBED_FAILURE_SHARE:.0%}, the share the job stops on); nothing "
            "was submitted"
        )
    groups = gs.row_groups([files[i] for i in usable], digests, vectors, [None] * len(usable))
    return {str(rows[usable[k]]["id"]): f"g{usable[groups[k]]}" for k in range(len(usable))}


def _read_rows(dataset: Union[str, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    if isinstance(dataset, str):
        with open(dataset, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        rows = [dict(r) if isinstance(r, Mapping) else r for r in dataset]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise DataPreparerOperatorError("dataset: pass a JSONL path or a list of row objects")
    for i, r in enumerate(rows):
        if r.get("id") is None:
            r["id"] = str(i)
        r["id"] = str(r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise DataPreparerOperatorError("dataset: two rows share an id")
    return rows


INPUTS_FILE = "auto_label_inputs.json"


def _inputs_key(rows, names, spec, settings) -> str:
    """A digest of everything that decides the job: rows, classes, spec file and settings."""
    import hashlib

    spec_digest = None
    if spec:
        with open(spec, "rb") as fh:
            spec_digest = hashlib.sha256(fh.read()).hexdigest()
    text = json.dumps(
        [rows, names, spec_digest, settings], sort_keys=True, default=str, ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_state(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_state(path: str, state: Mapping[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, sort_keys=True)


def _job_summary(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Read the job's own summary file; ``{}`` when it cannot be read.

    The file holds ``Status``, ``ShiftCheck`` and the ``Accepted...`` figures; the round's
    short summary names it under ``files.summary``.
    """
    path = (summary.get("files") or {}).get("summary")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (TypeError, OSError, ValueError):
        return {}


def _write_jsonl(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _check_fractions(fractions: Sequence[float]) -> None:
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise DataPreparerOperatorError(
            "split fractions must be three positive shares that sum to 1"
        )


def split_gold(
    gold: Sequence[Dict[str, Any]],
    label_field: str,
    fractions: Tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
    seed: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split gold rows into dev, val and test, class by class, with a seeded shuffle.

    Every class with at least three rows appears in all three splits. The same seed gives
    the same split.
    """
    _check_fractions(fractions)
    by_class: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in gold:
        by_class[r[label_field]].append(r)
    rng = random.Random(seed)
    out: Dict[str, List[Dict[str, Any]]] = {"dev": [], "val": [], "test": []}
    for label in sorted(by_class, key=str):
        rows = sorted(by_class[label], key=lambda r: r["id"])
        if len(rows) < 3:
            raise DataPreparerOperatorError(
                f"class {label!r} has {len(rows)} gold rows; every class needs at least 3"
            )
        rng.shuffle(rows)
        n_dev = max(1, round(fractions[0] * len(rows)))
        n_val = max(1, round(fractions[1] * len(rows)))
        n_dev = min(n_dev, len(rows) - n_val - 1)
        out["dev"] += rows[:n_dev]
        out["val"] += rows[n_dev : n_dev + n_val]
        out["test"] += rows[n_dev + n_val :]
    return out


def bootstrap_spec(
    classes: Union[Mapping[str, str], Sequence[str]],
    *,
    task_description: str,
    target_accuracy: float,
    label_field: str,
    input_field: str,
    image: bool,
) -> str:
    """The smallest spec the checks accept: use case, quality, label set, output schema."""
    names = list(classes)
    defs = classes if isinstance(classes, Mapping) else {}
    table = "\n".join(f"| {n} | {defs.get(n) or n} |" for n in names)
    field_note = (
        f"- **Input field:** `{input_field}` (file name under the image prefix); no text fields"
        if image
        else f"- **Input field:** `{input_field}`"
    )
    labels_json = " or ".join(f'"{n}"' for n in names)
    return (
        "# Auto-Labeling Specification\n\n"
        "## Use Case Context\n"
        f"{task_description}\n\n"
        "## Quality Standards\n"
        f"At least {round(target_accuracy * 100)}% of auto-accepted labels correct "
        "(certified lower bound on held-out gold). Uncertain rows go to a person.\n\n"
        "## Input Data\n"
        f"{field_note}\n"
        f"- **Ground-truth field:** `{label_field}`\n\n"
        "## Labelling Configuration\n"
        "### Label Set\n\n"
        "| Label | Definition |\n|---|---|\n"
        f"{table}\n\n"
        "## Output Schema\n\n"
        "Per record: a short reasoning sentence, then the final label (one of the Label Set). "
        "Ground truth is for scoring only and must not be read when predicting.\n\n"
        "```\n"
        f'{{"reasoning": "<one short sentence>", "label": {labels_json}}}\n'
        "```\n"
    )


# Arguments auto_label or the rounds it calls set themselves: never a round option.
_SET_BY_AUTO_LABEL = frozenset(
    {
        "corpus",
        "data",
        "dataset_name",
        "demos",
        "demos_per_class",
        "eval_data",
        "input_data",
        "iteration",
        "jury_models",
        "label_field",
        "label_set",
        "out",
        "project_dir",
        "region",
        "role_arn",
        "run_id",
        "s3_prefix",
        "selected_val_accuracy",
        "spec",
        "stage",
        "target",
        "task",
        "text_fields",
    }
)


def _check_round_options(round_options: Mapping[str, Any]) -> None:
    """Refuse an option name the rounds do not take, before any call is made."""
    import inspect

    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as _round

    taken = set()
    for fn in (_round.prepare_round, _round.run_labeling_round, _round.label_corpus):
        taken |= {
            n
            for n, prm in inspect.signature(fn).parameters.items()
            if prm.kind is not prm.VAR_KEYWORD
        }
    taken -= set(inspect.signature(auto_label).parameters) | _SET_BY_AUTO_LABEL
    unknown = sorted(set(round_options) - taken)
    if unknown:
        raise DataPreparerOperatorError(
            f"auto_label does not take {', '.join(unknown)} as a round option; nothing was "
            "called. Options it passes on: " + ", ".join(sorted(taken))
        )


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
@_telemetry_emitter(feature=Feature.DATA_PREPARATION, func_name="auto_label")
def auto_label(  # noqa: C901 pylint: disable=too-many-locals,too-many-arguments,too-many-statements,too-many-branches
    dataset: Union[str, Sequence[Mapping[str, Any]]],
    classes: Union[Mapping[str, str], Sequence[str]],
    target_accuracy: float = 0.9,
    *,
    project_dir: str,
    s3_prefix: str,
    role_arn: str,
    region: str,
    text_field: Optional[str] = None,
    image_field: Optional[str] = None,
    image_s3_prefix: Optional[str] = None,
    label_field: str = "label",
    task_description: str = "Assign each row exactly one class from the Label Set.",
    spec: Optional[str] = None,
    induce_rules: Optional[bool] = None,
    check_val: bool = False,
    group_near_copies: bool = True,
    jury_models: Optional[str] = None,
    generation_model_id: Optional[str] = None,
    split_fractions: Tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
    seed: int = 0,
    run_id: Optional[str] = None,
    dataset_name: Optional[str] = None,
    **round_options: Any,
) -> AutoLabelResult:
    """Label a dataset to a certified accuracy target in one call.

    ``dataset`` is a JSONL path or a list of rows. A row with a value in ``label_field``
    is a gold row; every other row is queued for labeling. Text rows are named by
    ``text_field``; image rows by ``image_field`` (a file name) and ``image_s3_prefix``
    (where those files already are). The call: splits the gold rows (text only) and freezes
    the split; writes a spec from ``classes`` (a list, or a name-to-definition map) and,
    for text, rules induced from dev; inspects the data; optionally scores val
    (``check_val``, report only); labels the queue with ``target_accuracy`` certified on
    held-out gold; writes ``report.html`` and ``report.md``.

    Paid calls, after every argument is checked: image rows with ``group_near_copies``
    read (S3 ``GetObject``) and embed (Bedrock ``InvokeModel``) each distinct gold image
    once; text rows with ``induce_rules`` make one Bedrock ``Converse`` call; ``check_val``
    runs one labeling job on val; the queue gets one labeling job.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling import auto_label

        result = auto_label("rows.jsonl", ["spam", "ham"], 0.9, project_dir="proj",
                            text_field="text", s3_prefix="s3://bucket/autolabel/",
                            role_arn=role_arn, region="us-west-2")
        result.certified, result.accuracy, result.review_dataset_arn

    Args:
        dataset: Rows, gold and queue together.
        classes: The label set.
        target_accuracy: The accuracy the certificate must reach, 0.85 to 0.99.
        project_dir: Where the splits, spec, run log, outputs and report go.
        s3_prefix: The run's S3 prefix.
        role_arn: The job's role.
        region: The job's region.
        text_field: The input text field (text rows).
        image_field: The input image-name field (image rows).
        image_s3_prefix: The s3:// prefix holding the images (image rows).
        label_field: The gold field.
        task_description: One line for the spec's use case and for rule induction.
        spec: A spec file to use instead of writing one.
        induce_rules: Induce rules from dev; default on for text, off for images.
        group_near_copies: Image rows: group near-copy gold images (:func:`near_copy_groups`)
            and pass the group as ``group_field``, so the certificate is not withheld for
            near copies across folds.
        check_val: Also label val and report its accuracy; never used to pick anything.
        jury_models: Comma-separated juror model ids; the job's default when ``None``.
        generation_model_id: The labeling model; the package default when ``None``.
        split_fractions: Dev, val and test shares of the gold rows.
        seed: The split seed.
        run_id: Names the run; the same id re-attaches. By default the id is a digest of
            the rows, classes, spec and settings, so a rerun with the same inputs in the
            same ``project_dir`` reuses the split, groups and spec and re-attaches.
        dataset_name: The labeled DataSet's name.
        **round_options: Passed to :func:`label_corpus` (``trained_vote``, ``image_quality``...).
            The val round gets the ones in ``JOB_OPTIONS`` (``kms_key_id``, ``vpc_config``...).

    Returns:
        An :class:`AutoLabelResult`.

    Raises:
        DataPreparerOperatorError: A bad argument, a class with too few gold rows, or any
            refusal of the steps it calls.
    """
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect.inputs import (
        inspect_labeling_data,
    )
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as _round
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.report.render import (
        write_report,
    )
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.seed.split_state import (
        freeze_split,
    )
    from sagemaker.ai_registry.data_preparer.auto_labeling.operators.spec.induce import (
        draft_labeling_spec,
    )

    if not 0.85 <= target_accuracy <= 0.99:
        raise DataPreparerOperatorError("target_accuracy must be between 0.85 and 0.99")
    if bool(text_field) == bool(image_field):
        raise DataPreparerOperatorError("pass exactly one of text_field and image_field")
    image = bool(image_field)
    if image and not (image_s3_prefix or "").startswith("s3://"):
        raise DataPreparerOperatorError("image rows need image_s3_prefix, an s3:// folder")
    if image and (check_val or induce_rules):
        raise DataPreparerOperatorError(
            "check_val and induce_rules apply to text rows; image rows use the gold file whole"
        )
    names = [str(c) for c in classes]
    if len(names) < 2 or len(set(names)) != len(names):
        raise DataPreparerOperatorError("classes: pass at least two distinct names")
    _check_fractions(split_fractions)
    _check_round_options(round_options)
    input_field = image_field if image else text_field
    induce_rules = (not image) if induce_rules is None else induce_rules

    rows = _read_rows(dataset)
    gold = [r for r in rows if r.get(label_field) not in (None, "")]
    queue = [
        {k: v for k, v in r.items() if k != label_field}
        for r in rows
        if r.get(label_field) in (None, "")
    ]
    if image and group_near_copies and any(GROUP_FIELD in r for r in rows):
        raise DataPreparerOperatorError(
            f"dataset: the column {GROUP_FIELD!r} is reserved for near-copy groups; "
            "rename it or pass group_near_copies=False with group_field"
        )
    unknown = {str(r[label_field]) for r in gold} - set(names)
    if unknown:
        raise DataPreparerOperatorError(f"gold labels outside classes: {sorted(unknown)[:5]}")
    if not queue:
        raise DataPreparerOperatorError("dataset has no unlabeled rows to label")
    per_class = defaultdict(int)
    for r in gold:
        per_class[str(r[label_field])] += 1
    short = [c for c in names if per_class[c] < MIN_GOLD_PER_CLASS]
    if short:
        raise DataPreparerOperatorError(
            f"classes with fewer than {MIN_GOLD_PER_CLASS} gold rows: {short[:5]}"
        )

    # The run is named by its inputs, not by the spec: rule induction is sampled, so a
    # rerun after a crash would write another spec and submit a second paid job. A rerun
    # with the same inputs reuses the split, the groups and the spec, and re-attaches.
    inputs_key = _inputs_key(
        rows,
        names,
        spec,
        dict(
            target=target_accuracy,
            text_field=text_field,
            image_field=image_field,
            image_s3_prefix=image_s3_prefix,
            label_field=label_field,
            task_description=task_description,
            induce_rules=induce_rules,
            group_near_copies=group_near_copies,
            jury_models=jury_models,
            generation_model_id=generation_model_id,
            split_fractions=list(split_fractions),
            seed=seed,
            dataset_name=dataset_name,
            round_options=round_options,
        ),
    )
    os.makedirs(project_dir, exist_ok=True)
    state_path = os.path.join(project_dir, INPUTS_FILE)
    prior = _read_state(state_path)
    resume = prior.get("inputs") == inputs_key
    splits_dir = os.path.join(project_dir, "splits")
    queue_path = os.path.join(project_dir, "queue.jsonl")
    _write_jsonl(queue_path, queue)
    counts = {"gold": len(gold), "queue": len(queue)}
    groups = None

    if image:
        gold_path = os.path.join(project_dir, "gold.jsonl")
        if group_near_copies and "group_field" not in round_options:
            # The job withholds the certificate when gold near copies sit in different folds
            # of the trained vote; one group per near-copy cluster keeps each in one fold.
            groups = prior.get("groups") if resume else None
            if groups is None:
                groups = near_copy_groups(
                    gold,
                    image_field,
                    image_s3_prefix,
                    region,
                    model_id=round_options.get("image_embedding_model"),
                )
            for r in gold:
                r[GROUP_FIELD] = groups.get(r["id"], f"u{r['id']}")
            for r in queue:
                r[GROUP_FIELD] = f"u{r['id']}"
            _write_jsonl(queue_path, queue)
            round_options["group_field"] = GROUP_FIELD
            counts["near_copy_groups"] = len({r[GROUP_FIELD] for r in gold})
        _write_jsonl(gold_path, gold)
        eval_path, has_dev = gold_path, False
    elif resume and prior.get("row_counts"):
        counts = dict(prior["row_counts"])  # the split is frozen: reuse it as it is
        eval_path, has_dev = os.path.join(splits_dir, "test.jsonl"), True
    else:
        parts = split_gold(gold, label_field, split_fractions, seed)
        for name, part in parts.items():
            _write_jsonl(os.path.join(splits_dir, f"{name}.jsonl"), part)
        frozen = freeze_split(
            splits_dir, [text_field], label_field=label_field, move_near_duplicates=True
        )
        counts.update({k: int(v) for k, v in frozen["rows"].items()})
        counts["moved_near_duplicates"] = len(frozen["moved_near_duplicates"])
        eval_path, has_dev = os.path.join(splits_dir, "test.jsonl"), True

    spec_path = spec or os.path.join(project_dir, "labeling_spec.md")
    reuse_spec = bool(
        resume and not spec and prior.get("spec_written") and os.path.isfile(spec_path)
    )
    if not spec and not reuse_spec:
        with open(spec_path, "w", encoding="utf-8") as fh:
            fh.write(
                bootstrap_spec(
                    classes,
                    task_description=task_description,
                    target_accuracy=target_accuracy,
                    label_field=label_field,
                    input_field=input_field,
                    image=image,
                )
            )
    seed_path = os.path.join(splits_dir, "dev.jsonl") if has_dev else eval_path
    inspect_kwargs = {"text_fields": [input_field]}
    data = inspect_labeling_data(
        spec=spec_path, corpus=queue_path, seed=seed_path, region=region, **inspect_kwargs
    )
    if image:
        data = data.model_copy(update={"text_fields": []})
    if data.task != "classification":
        raise DataPreparerOperatorError(f"auto_label labels classification; detected {data.task!r}")
    if induce_rules and has_dev and not spec and not reuse_spec:
        draft = draft_labeling_spec(
            project_dir,
            data,
            task_hint=task_description,
            **({"model_id": generation_model_id} if generation_model_id else {}),
        )
        with open(spec_path, "w", encoding="utf-8") as fh:
            fh.write(draft.spec + "\n")
        data = inspect_labeling_data(
            spec=spec_path, corpus=queue_path, seed=seed_path, region=region, **inspect_kwargs
        )
    _write_state(
        state_path,
        {
            "inputs": inputs_key,
            "row_counts": counts,
            "groups": groups,
            "spec_written": not spec,
        },
    )

    model = {"generation_model_id": generation_model_id} if generation_model_id else {}
    job_options = {k: round_options[k] for k in JOB_OPTIONS if k in round_options}
    val_accuracy = None
    if check_val and has_dev:
        val = _round.run_labeling_round(
            project_dir,
            data,
            spec=spec_path,
            stage="val",
            s3_prefix=s3_prefix,
            role_arn=role_arn,
            run_id=f"val-{inputs_key[:8]}",
            dataset_name=(dataset_name or "autolabel") + "-val",
            **model,
            **job_options,
        )
        val_accuracy = val.accuracy

    rid = run_id or f"auto-{inputs_key[:8]}-{seed}"
    options = dict(model)
    if image:
        options.update(image_field=image_field, image_s3_prefix=image_s3_prefix)
        options["image_shift_check"] = "Withhold"
    options.update(round_options)
    result = _round.label_corpus(
        project_dir,
        data,
        corpus=queue_path,
        dataset_name=dataset_name or f"autolabel-{rid}",
        s3_prefix=s3_prefix,
        role_arn=role_arn,
        spec=spec_path,
        target=target_accuracy,
        jury_models=jury_models,
        run_id=rid,
        demos_per_class=0 if (image or not has_dev) else 2,
        selected_val_accuracy=val_accuracy,
        eval_data=eval_path,
        **options,
    )
    report_paths: List[str] = []
    try:
        report = write_report(project_dir, dataset=result.dataset_arn or "", fmt="both")
        report_paths = [str(p) for p in (report or {}).get("paths", [])] or [
            p
            for p in (
                os.path.join(project_dir, "report.html"),
                os.path.join(project_dir, "report.md"),
            )
            if os.path.isfile(p)
        ]
    except DataPreparerOperatorError as e:  # the labels exist; say why the report did not
        result.warnings.append(f"report not written: {e}")
    summary = result.summary or {}
    job = _job_summary(summary)
    shift = job.get("ShiftCheck")
    passed = None
    if shift is not None:
        passed = bool(
            shift.get("Ran")
            and not shift.get("Flag")
            and (shift.get("RowsEach") or 0) >= MIN_SHIFT_ROWS
        )
    return AutoLabelResult(
        project_dir=project_dir,
        spec=spec_path,
        run_id=result.run_id,
        row_counts=counts,
        certified=summary.get("status") == "Certified",
        accuracy=result.accuracy,
        lower_bound_95=result.lower_bound_95,
        dataset_arn=result.dataset_arn,
        review_dataset_arn=result.review_dataset_arn,
        kept_accuracy=job.get("AcceptedHeldOutAccuracy"),
        kept_lower_bound_95=job.get("AcceptedLowerBound95"),
        kept_rows=job.get("AcceptedHeldOutRows"),
        shift_check=shift,
        shift_check_passed=passed,
        val=val_accuracy,
        held_out_report=result.held_out_report,
        report_paths=report_paths,
        summary=summary,
        warnings=list(result.warnings),
    )
