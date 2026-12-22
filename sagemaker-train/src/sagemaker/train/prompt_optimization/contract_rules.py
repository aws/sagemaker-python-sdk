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
"""Cross-field rules of the PromptOptimizer contract.

``PromptOptimizer.optimize()`` runs :func:`check_request` before any AWS create
call. The only AWS reads it may make are passed in as callables (an S3 reader for
the rows, a component lister for ``from_endpoint``, and two ``DescribeHubContent``
reads: a hub model's document for the EULA check and the held-out criteria's
existence), so every rule is testable offline and skipped only when its input is
not readable from the caller.
"""

from __future__ import absolute_import

import json
import logging
import math
import re
import warnings
from typing import Any, Callable, Dict, List, Optional

from .candidate import KIND_ENDPOINT, KIND_HUB, PromptOptimizationCandidate
from .grader import Grader, _evaluator_kind, _is_arn
from .telemetry import fail, tag_rule

MAX_OPTIMIZATION_ROWS = 100  # APO's evaluationSamples cap per template
LOW_MAX_TOKENS = 4000  # below this APO's own rewrites can be cut (D1)

Row = Dict[str, Any]
_logger = logging.getLogger(__name__)


@tag_rule("decoding")
def check_decoding(max_tokens: Optional[int], temperature: Optional[float]) -> None:
    """``max_tokens`` >= 1 (warn below 4000) and ``temperature`` in [0, 1], when set."""
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(
                "[PySDK Error] max_tokens must be an integer >= 1; got %r" % (max_tokens,)
            )
        if max_tokens < LOW_MAX_TOKENS:
            warnings.warn(
                "max_tokens=%d is also applied by APO to its own rewriter model; below %d its "
                "rewrites can be cut and APO then returns the prompt unchanged"
                % (max_tokens, LOW_MAX_TOKENS),
                UserWarning,
                stacklevel=3,
            )
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0.0 <= float(temperature) <= 1.0
        ):
            raise ValueError(
                "[PySDK Error] temperature must be a number in [0, 1]; got %r" % (temperature,)
            )


@tag_rule("grader")
def check_grader(task: Any, evaluation: Any) -> Grader:
    """Exactly one grader, given as a :class:`Grader` (which holds one form)."""
    grader = getattr(task, "grader", None)
    if grader is None:
        if evaluation is not None:
            raise NotImplementedError(
                "task.grader omitted: using the evaluator evaluation.criteria names is not "
                "built yet; pass task.grader"
            )
        raise ValueError("[PySDK Error] task.grader is required (exactly one Grader)")
    if not isinstance(grader, Grader):
        raise ValueError("[PySDK Error] task.grader must be a Grader")
    return grader


def _bound_inputs(row: Row, placeholders: List[str]) -> List[Any]:
    """The value each placeholder takes for this row (a ``messages`` row: its user turn)."""
    if _binds_messages(row, placeholders):
        from .dataset_source import messages_user_turn

        return [messages_user_turn(row)]
    return [row.get(p) for p in placeholders]


def _normalized(value: Any) -> Any:
    """Strip, lowercase and collapse internal whitespace of a string value."""
    return " ".join(value.split()).lower() if isinstance(value, str) else value


def _input_key(row: Row, placeholders: List[str]) -> str:
    """Overlap key: the bound inputs, normalized so a case or spacing variant matches."""
    values = [_normalized(v) for v in _bound_inputs(row, placeholders)]
    return json.dumps(values, sort_keys=True, default=str)


def _binds_messages(row: Row, placeholders: List[str]) -> bool:
    """A ``messages`` row fills a one-placeholder template from its user turn.

    This is how ``rows_to_apo_samples`` binds it; a multi-placeholder template needs columns.
    """
    return isinstance(row, dict) and "messages" in row and len(placeholders) == 1


def _missing_placeholders(rows: List[Row], placeholders: List[str]) -> List[str]:
    missing = []
    for index, row in enumerate(rows):
        if _binds_messages(row, placeholders):
            continue
        absent = [p for p in placeholders if not isinstance(row, dict) or p not in row]
        if absent:
            missing.append("row %d lacks %s" % (index, ", ".join(absent)))
    return missing


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def grader_needs_reference(grader: Any) -> bool:
    """True when the grader scores each row against its gold answer.

    A code scorer (``lambda_arn``, a ``RewardFunction`` evaluator, a composite) is
    handed APO's ``golds``, so a row without one cannot be scored. A judge rubric
    may grade the response alone. An evaluator given as an ARN is resolved only in
    ``Prepare``, so its kind (and this rule) is unknown here.
    """
    form = getattr(grader, "form", None)
    if form in ("lambda_arn", "evaluators"):
        return True
    if form == "evaluator" and not _is_arn(grader.evaluator):
        return _evaluator_kind(grader.evaluator) == "code"
    return False


def _missing_references(rows: List[Row], reference_field: str) -> List[int]:
    from .dataset_source import row_reference

    return [
        index
        for index, row in enumerate(rows)
        if isinstance(row, dict) and _is_blank(row_reference(row, reference_field))
    ]


@tag_rule("rows")
def check_rows(
    task_rows: Optional[List[Row]],
    eval_rows: Optional[List[Row]],
    placeholders: List[str],
    reference_field: Optional[str] = None,
) -> None:
    """Row-count, placeholder, reference and overlap rules on the rows readable here.

    ``None`` means not readable here (the run's ``Prepare`` step checks those).
    ``reference_field`` set: every task row needs a non-empty gold answer (the
    column, or for ``messages`` rows ``reference_answer`` / the assistant turn);
    ``None`` skips the rule (a grader that does not read one).
    Two rows are "in common" when every placeholder has the same value: the same
    input would leak into the held-out score.
    """
    for label, rows in (("task.dataset", task_rows), ("evaluation.dataset", eval_rows)):
        if rows is None:
            continue
        if not rows:
            raise fail("rows.empty", "[PySDK Error] %s has no rows" % label)
        missing = _missing_placeholders(rows, placeholders)
        if missing:
            raise fail(
                "rows.missing_placeholder",
                "[PySDK Error] every {{placeholder}} must be a column of every %s row: %s"
                % (label, "; ".join(missing[:5]) + ("; ..." if len(missing) > 5 else "")),
            )
    if task_rows is not None and len(task_rows) > MAX_OPTIMIZATION_ROWS:
        raise fail(
            "rows.too_many",
            "[PySDK Error] task.dataset has %d rows; APO takes at most %d (no rows are dropped "
            "for you)" % (len(task_rows), MAX_OPTIMIZATION_ROWS),
        )
    if task_rows is not None and reference_field is not None:
        blank = _missing_references(task_rows, reference_field)
        if blank:
            raise fail(
                "rows.missing_reference",
                "[PySDK Error] every task.dataset row needs a non-empty gold answer for the "
                "grader, which scores against it (column %r; for messages rows "
                "reference_answer or the assistant turn): %s. Fill it in, or set "
                "reference_field to the gold-answer column"
                % (
                    reference_field,
                    ", ".join("row %d" % i for i in blank[:5])
                    + (", ..." if len(blank) > 5 else ""),
                ),
            )
    if task_rows is not None and eval_rows is not None:
        eval_keys = {_input_key(r, placeholders) for r in eval_rows}
        shared: Dict[str, int] = {}
        for index, row in enumerate(task_rows):
            key = _input_key(row, placeholders)
            if key in eval_keys and key not in shared:
                shared[key] = index
        if shared:
            examples = [
                "task row %d %s"
                % (i, json.dumps(_bound_inputs(task_rows[i], placeholders), default=str))
                for i in list(shared.values())[:3]
            ]
            raise fail(
                "rows.overlap",
                "[PySDK Error] %d row(s) appear in both task.dataset and evaluation.dataset "
                "(compared ignoring case and spacing), e.g. %s; the evaluation rows must be "
                "held out"
                % (len(shared), "; ".join(examples) + ("; ..." if len(shared) > 3 else "")),
            )


# --- task as a caller-built APO input file (S15) ------------------------------ #
APO_GRADER_KEYS = ("evaluationMetricLambdaArn", "customLLMJConfig")


def sample_inputs(sample: Any) -> Dict[str, Any]:
    """One APO sample's ``inputVariables`` (``[{name: value}, ...]`` or a dict) as a dict."""
    variables = sample.get("inputVariables") if isinstance(sample, dict) else None
    if isinstance(variables, dict):
        return dict(variables)
    out: Dict[str, Any] = {}
    for item in variables if isinstance(variables, list) else []:
        if isinstance(item, dict):
            out.update(item)
    return out


@tag_rule("apo_file")
def check_apo_file(text: str, uri: str = "the APO input file") -> Dict[str, Any]:
    """Validate a caller-built APO input file; return its one document.

    One line (one ``templateId``), ``promptTemplate`` present, 1-100
    ``evaluationSamples``, every ``{{placeholder}}`` in every sample's
    ``inputVariables``, exactly one grader kind (``evaluationMetricLambdaArn`` or
    ``customLLMJConfig``; no APO default judge, D3), and no ``steeringCriteria``
    beside it.
    """
    from .prompt_template import PromptTemplate

    lines = [line for line in str(text or "").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(
            "[PySDK Error] %s must hold exactly one line (one templateId); it has %d"
            % (uri, len(lines))
        )
    try:
        doc = json.loads(lines[0])
    except ValueError as exc:
        raise ValueError("[PySDK Error] %s is not JSON: %s" % (uri, exc))
    if not isinstance(doc, dict):
        raise ValueError("[PySDK Error] %s must hold one JSON object" % uri)
    if not isinstance(doc.get("templateId"), str) or not doc["templateId"].strip():
        raise ValueError("[PySDK Error] %s has no templateId" % uri)
    template = doc.get("promptTemplate")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("[PySDK Error] %s has no promptTemplate" % uri)
    samples = doc.get("evaluationSamples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("[PySDK Error] %s has no evaluationSamples" % uri)
    if len(samples) > MAX_OPTIMIZATION_ROWS:
        raise fail(
            "apo_file.too_many",
            "[PySDK Error] %s has %d evaluationSamples; APO takes at most %d"
            % (uri, len(samples), MAX_OPTIMIZATION_ROWS),
        )
    placeholders = PromptTemplate(template).variables
    missing = []
    for index, sample in enumerate(samples):
        absent = [p for p in placeholders if p not in sample_inputs(sample)]
        if absent:
            missing.append("sample %d lacks %s" % (index, ", ".join(absent)))
    if missing:
        raise ValueError(
            "[PySDK Error] every {{placeholder}} must be in every sample's inputVariables "
            "in %s: %s" % (uri, "; ".join(missing[:5]) + ("; ..." if len(missing) > 5 else ""))
        )
    kinds = [key for key in APO_GRADER_KEYS if doc.get(key)]
    if len(kinds) != 1:
        raise ValueError(
            "[PySDK Error] %s must name exactly one grader kind (%s); it has %s"
            % (uri, " or ".join(APO_GRADER_KEYS), " and ".join(kinds) or "none")
        )
    if doc.get("steeringCriteria"):
        raise ValueError(
            "[PySDK Error] %s has steeringCriteria beside its grader (%s); remove one"
            % (uri, kinds[0])
        )
    return doc


def apo_file_rows(doc: Dict[str, Any]) -> List[Row]:
    """The file's samples as rows (``{placeholder: value}``), for the overlap rule."""
    return [sample_inputs(s) for s in doc.get("evaluationSamples") or []]


@tag_rule("eval_rows")
def check_file_eval_rows(
    eval_rows: Optional[List[Row]], placeholders: List[str], reference_field: str
) -> None:
    """Each eval row carries every placeholder of the file's template and the reference."""
    if eval_rows is None:
        return
    if not eval_rows:
        raise ValueError("[PySDK Error] evaluation.dataset has no rows")
    missing = _missing_placeholders(eval_rows, list(placeholders) + [reference_field])
    if missing:
        raise ValueError(
            "[PySDK Error] every evaluation.dataset row must carry the APO file's "
            "{{placeholders}} and %r: %s"
            % (reference_field, "; ".join(missing[:5]) + ("; ..." if len(missing) > 5 else ""))
        )


@tag_rule("inference_component")
def check_inference_component(
    candidate: PromptOptimizationCandidate,
    list_components: Optional[Callable[[str], List[str]]],
) -> None:
    """Check ``inference_component`` for ``from_endpoint``.

    It is required when the endpoint hosts several components, and refused when it hosts one or
    none.

    ``list_components(endpoint_name)`` returns the endpoint's component names
    (``ListInferenceComponents``); ``None`` skips the rule (offline).
    """
    if candidate.kind != KIND_ENDPOINT or list_components is None:
        return
    names = list(list_components(candidate.identifier))
    chosen = candidate.inference_component
    if len(names) > 1 and not chosen:
        raise ValueError(
            "[PySDK Error] endpoint %s hosts %d inference components (%s); name one with "
            "from_endpoint(..., inference_component=...)"
            % (candidate.identifier, len(names), ", ".join(sorted(names)))
        )
    if len(names) <= 1 and chosen:
        raise ValueError(
            "[PySDK Error] endpoint %s hosts %s inference component, so inference_component "
            "is refused; target the endpoint itself"
            % (candidate.identifier, "one" if names else "no")
        )
    if chosen and chosen not in names:
        raise ValueError(
            "[PySDK Error] endpoint %s has no inference component %r (it has %s)"
            % (candidate.identifier, chosen, ", ".join(sorted(names)))
        )


def _has_eula(node: Any) -> bool:
    """True when a hub model document names a hosting EULA anywhere.

    That is at the top level or in an inference config: ``HostingEulaUri`` set, as JumpStart's
    ``is_gated_model`` reads.
    """
    if isinstance(node, dict):
        if node.get("HostingEulaUri"):
            return True
        return any(_has_eula(value) for value in node.values())
    if isinstance(node, list):
        return any(_has_eula(value) for value in node)
    return False


@tag_rule("eula")
def check_eula(
    candidate: Any, read_hub_document: Optional[Callable[[str], Dict[str, Any]]]
) -> None:
    """A gated hub model needs ``accept_eula=True`` (refused before anything deploys).

    ``read_hub_document`` returns the model's ``HubContentDocument`` (parsed) from
    ``DescribeHubContent``; None (offline) skips the check. A document that cannot
    be read is logged and the check skipped: the deploy step still sends the flag.
    """
    if getattr(candidate, "kind", None) != KIND_HUB or candidate.accept_eula:
        return
    if read_hub_document is None:
        return
    try:
        document = read_hub_document(candidate.identifier)
    except Exception as exc:  # noqa: BLE001 -- no read access is not a refusal
        _logger.warning(
            "optimize: could not read the hub document of %s (%r); EULA not checked",
            candidate.identifier,
            exc,
        )
        return
    if _has_eula(document):
        raise fail(
            "eula.not_accepted",
            "[PySDK Error] %s is a gated model with a license (EULA). Pass "
            "accept_eula=True to from_hub_model only after the customer accepted it."
            % candidate.identifier,
        )


@tag_rule("hosting_config")
def check_hosting_config(
    candidate: Any, read_hosting_specs: Optional[Callable[[str], Any]]
) -> None:
    """A named hosting config must exist and support the requested instance type.

    ``read_hosting_specs`` returns the model's JumpStart specs for a hub model ARN;
    None (offline, no name given) skips the rule. Specs that cannot be read are
    refused when a name is given: the grader Lambda is created after this rule, and
    a name nobody could check should not leave one behind.
    """
    if getattr(candidate, "kind", None) != KIND_HUB:
        return
    config_name = getattr(candidate, "hosting_config_name", None)
    if not config_name or read_hosting_specs is None:
        return
    from .target_deploy import check_hosting_config as check_specs
    from .target_deploy import parse_hub_model_arn

    try:
        specs = read_hosting_specs(candidate.identifier)
    except Exception as exc:  # noqa: BLE001 -- fail closed: a name was asked for
        raise fail(
            "hosting_config.unreadable",
            "[PySDK Error] could not read the hosting configs of %s to check "
            "hosting_config_name=%r: %s" % (candidate.identifier, config_name, exc),
        )
    _hub, model_id, _version = parse_hub_model_arn(candidate.identifier)
    try:
        check_specs(specs, model_id, config_name, candidate.instance_type)
    except ValueError as exc:
        raise fail("hosting_config.invalid", str(exc))


_HUB_CONTENT_PARTS = re.compile(
    r"^arn:aws[a-z-]*:sagemaker:[^:]+:[^:]*:hub-content/([^/]+)/([^/]+)/([^/]+)/([^/]+)$"
)


def parse_hub_content_arn(arn: str) -> Optional[Dict[str, str]]:
    """``{hub, type, name, version}`` of a hub-content ARN, else None."""
    match = _HUB_CONTENT_PARTS.match(str(arn or ""))
    if not match:
        return None
    hub, kind, name, version = match.groups()
    return {"hub": hub, "type": kind, "name": name, "version": version}


@tag_rule("criteria")
def check_criteria(
    evaluation: Any, describe_hub_content: Optional[Callable[..., Dict[str, Any]]]
) -> None:
    """The held-out criteria ARN must name hub content that exists.

    A missing one would only fail at the eval steps, where the service answers the
    pipeline with an unknown error and the step reports ``Rate exceeded`` after its
    retries, not the real reason. ``describe_hub_content`` is ``DescribeHubContent``
    with the caller's credentials; None (offline) skips the check. Only "not found"
    refuses: any other error (no read access from here, throttling) is logged and
    the check skipped, because the eval jobs read it with their own role.
    """
    if evaluation is None or describe_hub_content is None:
        return
    from .target_deploy import _is_not_found  # the package's one "not found" rule

    criteria = getattr(evaluation, "criteria", None)
    parts = parse_hub_content_arn(criteria)
    if parts is None:
        # The eval config accepts any hub-content ARN; one without all four parts
        # (hub/type/name/version) cannot name content, so it would fail at the evals.
        raise ValueError(
            "[PySDK Error] evaluation criteria %r is not a full hub-content ARN "
            "(...:hub-content/<hub>/JsonDoc/<name>/<version>)" % (criteria,)
        )
    try:
        describe_hub_content(
            HubName=parts["hub"],
            HubContentType=parts["type"],
            HubContentName=parts["name"],
            HubContentVersion=parts["version"],
        )
    except Exception as exc:  # noqa: BLE001 -- only "not found" is a refusal
        if _is_not_found(exc):
            raise fail(
                "criteria.not_found",
                "[PySDK Error] evaluation criteria %s does not exist (%s). Pass the ARN "
                "of an existing hub-content JsonDoc." % (criteria, exc),
            )
        _logger.warning(
            "optimize: could not read the evaluation criteria %s (%r); not checked",
            criteria,
            exc,
        )


@tag_rule("request")
def check_request(
    candidate: Any,
    task: Any,
    evaluation: Any,
    max_tokens: Optional[int],
    temperature: Optional[float],
    task_rows: Optional[List[Row]] = None,
    eval_rows: Optional[List[Row]] = None,
    list_components: Optional[Callable[[str], List[str]]] = None,
    apo_doc: Optional[Dict[str, Any]] = None,
    reference_field: str = "response",
    read_hub_document: Optional[Callable[[str], Dict[str, Any]]] = None,
    describe_hub_content: Optional[Callable[..., Dict[str, Any]]] = None,
    read_hosting_specs: Optional[Callable[[str], Any]] = None,
) -> None:
    """Every cross-field rule, in the order a caller would fix them.

    A string ``task`` (an APO input file) carries its own grader and rows:
    ``apo_doc`` is the file's checked document when it was readable here (else
    ``Prepare`` checks it and the eval rows).
    """
    if not isinstance(candidate, PromptOptimizationCandidate):
        raise ValueError(
            "[PySDK Error] candidate must be a PromptOptimizationCandidate (use a from_* "
            "constructor)"
        )
    check_decoding(max_tokens, temperature)
    check_eula(candidate, read_hub_document)
    check_hosting_config(candidate, read_hosting_specs)
    if isinstance(task, str):
        if apo_doc is not None:
            from .prompt_template import PromptTemplate

            placeholders = PromptTemplate(apo_doc["promptTemplate"]).variables
            check_file_eval_rows(eval_rows, placeholders, reference_field)
            check_rows(apo_file_rows(apo_doc), eval_rows, placeholders)
    else:
        check_grader(task, evaluation)
        check_rows(
            task_rows,
            eval_rows,
            list(task.placeholders),
            task.reference_field if grader_needs_reference(task.grader) else None,
        )
    check_inference_component(candidate, list_components)
    check_criteria(evaluation, describe_hub_content)
