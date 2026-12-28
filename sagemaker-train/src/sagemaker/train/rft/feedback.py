"""Rollout feedback client for reporting completion and rewards to the RFT Runtime Service."""

from __future__ import absolute_import, annotations

import inspect
import json
import logging
import os
import random
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlparse

import requests as req_lib

from sagemaker.core.token_generator import generate_token
from sagemaker.train.rft.models import RolloutMetadata

logger = logging.getLogger(__name__)

_TRAJECTORY_ALREADY_PROCESSED_MARKERS = (
    "not in valid status",
    "Cannot transition trajectory",
)

# CompleteRollout and UpdateReward reject a transition that the trajectory's current
# status does not allow with HTTP 400 ValidationException and a Message of the form
# "Cannot transition trajectory <id> to <target> from current status: <status>".
# Other validation failures share the status and the code, so the prefix is what
# tells this case apart. Only a status that is final for the agent is skipped
# ("terminal" below; the platform may still move reward_received on): a trajectory
# still "registered" (the agent never sampled) is an error the caller must see.
_ALREADY_PROCESSED_STATUS_CODE = 400
_ALREADY_PROCESSED_ERROR_CODE = "ValidationException"
_ALREADY_PROCESSED_MESSAGE_PREFIX = "Cannot transition trajectory "
_CURRENT_STATUS_MARKER = " from current status: "
_TERMINAL_STATUSES = frozenset({"failed", "processed", "reward_received"})
_NOT_FOUND_STATUS_CODE = 404

# Longest service error Message kept on a RolloutFeedbackHTTPError; longer ones are cut.
_MAX_KEPT_ERROR_MESSAGE_LENGTH = 2048


# Stop reasons accepted by the runtime service's ``/complete-rollout`` API.
# "simulated_user_done" means the user simulator ended the conversation.
_VALID_STOP_REASONS = frozenset(
    {"agent_done", "simulated_user_done", "max_turns", "timeout", "error"}
)

# Client-side limits that mirror the runtime service model. String lengths are
# counted in UTF-16 code units, as the service counts them, so a character
# outside the Basic Multilingual Plane (e.g. an emoji) counts as two.
_MAX_ERROR_MESSAGE_LENGTH = 16384
_MAX_REWARD_DIAGNOSTICS_ENTRIES = 50
_MAX_REWARD_DIAGNOSTICS_KEY_LENGTH = 128
_MAX_REWARD_DIAGNOSTICS_VALUE_LENGTH = 1024

# Longest service error code kept for logging; longer codes are cut.
_MAX_LOGGED_ERROR_CODE_LENGTH = 128

# Retry policy for runtime service requests. Attempts include the first one.
# Only these statuses and transport errors (connection failures and timeouts)
# are retried; every other status and any token failure fails at once.
_MAX_ATTEMPTS = 3
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRY_BASE_DELAY_SECONDS = 1.0
_RETRY_MAX_DELAY_SECONDS = 2.0

# Time budget of one runtime service call, across all its attempts and backoffs.
# A retry is started only if at least _MIN_ATTEMPT_SECONDS of it is left, and
# each attempt's timeouts are cut to what is left.
_REQUEST_DEADLINE_SECONDS = 60.0
_MIN_ATTEMPT_SECONDS = 1.0
# Per-attempt timeouts passed to requests as (connect, read). The read timeout
# bounds each wait for response bytes, not the whole response.
_CONNECT_TIMEOUT_SECONDS = 5.0
_READ_TIMEOUT_SECONDS = 25.0


def _is_trajectory_already_processed(error: str) -> bool:
    """Return True if the error text indicates the trajectory was already completed.

    Kept for errors whose text carries the service message, such as an inference
    client error raised by the handler. A RolloutFeedbackHTTPError does not carry the
    message in its text; use ``_is_already_processed_error`` for it.
    """
    return any(marker in error for marker in _TRAJECTORY_ALREADY_PROCESSED_MARKERS)


class RolloutFeedbackHTTPError(req_lib.HTTPError):
    """An error response (HTTP 3xx, 4xx or 5xx) from the RFT Runtime Service.

    Subclasses ``requests.HTTPError``, so code that catches ``requests.HTTPError``
    keeps working, and ``str(error)`` is the same text ``raise_for_status()`` gives
    (e.g. "400 Client Error: Bad Request for url: ..."), or "<status> Redirect not
    followed" for a 3xx. ``response`` is the response.

    Attributes:
        status_code: The HTTP status code.
        error_code: The bare service error code (e.g. "ValidationException"), from
            ``__type`` in the JSON body or the ``x-amzn-ErrorType`` header, or "unknown".
        error_message: The service's ``Message`` from the JSON body, or "" if there is
            none; cut to 2048 characters. It may name identifiers from the request, so
            this module never logs it.
    """

    def __init__(
        self,
        *args: Any,
        status_code: int = 0,
        error_code: str = "unknown",
        error_message: str = "",
        **kwargs: Any,
    ) -> None:
        """Create the error; ``args`` and ``kwargs`` go to ``requests.HTTPError``.

        The fields have defaults so the error can be pickled and copied.
        """
        super().__init__(*args, **kwargs)
        self.status_code = status_code
        self.error_code = error_code
        self.error_message = error_message

    @classmethod
    def from_response(cls, text: str, response: Any) -> "RolloutFeedbackHTTPError":
        """Build the error for ``response``, with ``text`` as its string form."""
        return cls(
            text,
            response=response,
            status_code=response.status_code,
            error_code=_error_code(response),
            error_message=_error_body_message(response),
        )


def _is_already_processed_error(error: BaseException) -> bool:
    """Return True if ``error`` rejects a transition from a terminal status.

    Matches on the status code, the error code, the fixed start of the service
    message (see ``_ALREADY_PROCESSED_MESSAGE_PREFIX``) and its current status,
    which must be in ``_TERMINAL_STATUSES``; never on ``str(error)``.
    """
    return (
        isinstance(error, RolloutFeedbackHTTPError)
        and error.status_code == _ALREADY_PROCESSED_STATUS_CODE
        and error.error_code == _ALREADY_PROCESSED_ERROR_CODE
        and error.error_message.startswith(_ALREADY_PROCESSED_MESSAGE_PREFIX)
        and error.error_message.rpartition(_CURRENT_STATUS_MARKER)[2].strip() in _TERMINAL_STATUSES
    )


def _is_not_found_error(error: BaseException) -> bool:
    """Return True if ``error`` is an HTTP 404 response from the service."""
    return (
        isinstance(error, RolloutFeedbackHTTPError) and error.status_code == _NOT_FOUND_STATUS_CODE
    )


def _utf16_len(text: str) -> int:
    """Return the length of ``text`` in UTF-16 code units.

    A lone surrogate is counted as one unit instead of raising.
    """
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _truncate_utf16(text: str, limit: int) -> str:
    """Return the longest prefix of ``text`` that fits in ``limit`` UTF-16 code units.

    Python strings are sequences of code points, so cutting between code points
    never splits a surrogate pair: a character that needs two units and would
    straddle the limit is dropped whole.
    """
    units = 0
    for index, char in enumerate(text):
        units += 2 if ord(char) > 0xFFFF else 1
        if units > limit:
            return text[:index]
    return text


def _replace_lone_surrogates(text: str) -> str:
    """Return ``text`` with every lone UTF-16 surrogate replaced by U+FFFD.

    A high and a low surrogate that arrive as two separate code points are
    joined into the one character they encode. The result is valid Unicode,
    so the request body can be decoded by a strict JSON parser. This relies on
    the outer ``json.dumps`` of the HTTP body keeping its default
    ``ensure_ascii=True``, which escapes every non-ASCII character.
    """
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _validate_stop_reason(stop_reason: Optional[str]) -> None:
    """Raise ValueError if ``stop_reason`` is set and not an allowed value.

    A value that is not a string is rejected by type, before the membership
    check, so an unhashable value (e.g. a list) raises ValueError rather than
    TypeError. Its message names only the type.
    """
    if stop_reason is None:
        return
    if not isinstance(stop_reason, str):
        raise ValueError(f"stop_reason must be a str or None, got {type(stop_reason).__name__}.")
    if stop_reason not in _VALID_STOP_REASONS:
        allowed = ", ".join(sorted(_VALID_STOP_REASONS))
        raise ValueError(f"stop_reason must be one of: {allowed}; got {stop_reason!r}.")


def _validate_completion_args(stop_reason: Optional[str], error_message: Optional[str]) -> None:
    """Validate the optional ``complete_rollout`` arguments.

    A non-empty ``error_message`` with a status other than "failed" is
    not an error here; complete_rollout() drops it with a warning instead.

    Raises:
        ValueError: If ``stop_reason`` is not an allowed value.
        TypeError: If ``error_message`` is neither None nor a string.
    """
    _validate_stop_reason(stop_reason)
    if error_message is not None and not isinstance(error_message, str):
        raise TypeError(f"error_message must be a str, got {type(error_message).__name__}.")


def _normalize_error_message(status: str, error_message: Optional[str]) -> str:
    """Return the ``ErrorMessage`` to send, or "" to omit it.

    The service only accepts the message with status "failed", so with any other
    status a non-empty message is dropped, rather than failing the whole
    completion, with a warning that names only its length (in UTF-16 code units,
    before truncation) and the status.

    For "failed", the message is first cut to ``_MAX_ERROR_MESSAGE_LENGTH + 1`` code
    points, so the surrogate replacement never runs over an arbitrarily long
    text. This keeps the result exact: every code point is at least one UTF-16
    unit, so no character derived from a later code point can fit in the limit,
    and the extra code point lets a split surrogate pair that ends at the limit
    be joined. Lone surrogates are then replaced, so a split pair is joined
    before truncation and can never be cut in half, and the result is truncated
    to the service limit.
    """
    if not error_message:
        return ""
    if status != "failed":
        # Replacement keeps the UTF-16 length (a lone surrogate and U+FFFD are one
        # unit each, a split pair and the joined character two), so the raw text
        # gives the same length without replacing it.
        logger.warning(
            "Dropping error_message (length=%d UTF-16 code units): it is only "
            'sent with status "failed"; got status %s',
            _utf16_len(error_message),
            status,
        )
        return ""
    head = error_message[: _MAX_ERROR_MESSAGE_LENGTH + 1]
    return _truncate_utf16(_replace_lone_surrogates(head), _MAX_ERROR_MESSAGE_LENGTH)


def _check_diagnostics_container(diagnostics: Any) -> None:
    """Check that ``diagnostics`` is a mapping with no more than the allowed entries.

    The entry count is checked before any value is encoded.

    Raises:
        TypeError: If ``diagnostics`` is not a mapping.
        ValueError: If ``diagnostics`` has too many entries.
    """
    if not isinstance(diagnostics, Mapping):
        raise TypeError(f"diagnostics must be a mapping, got {type(diagnostics).__name__}.")
    if len(diagnostics) > _MAX_REWARD_DIAGNOSTICS_ENTRIES:
        raise ValueError(
            f"diagnostics may have at most {_MAX_REWARD_DIAGNOSTICS_ENTRIES} entries; "
            f"got {len(diagnostics)}."
        )


def _coerce_diagnostics_entry(index: int, key: Any, value: Any) -> Tuple[str, str]:
    """Validate one diagnostics entry and return its key and its value as a string.

    String values are kept as is; any other value is encoded with
    ``json.dumps(allow_nan=False, ensure_ascii=False)``. Lone surrogates in the
    key and the value are replaced (see ``_replace_lone_surrogates``) before
    the lengths are checked. Error messages name the entry by its position and
    never include the key or value, which may be sensitive.

    Raises:
        TypeError: If ``key`` is not a string.
        ValueError: If the key or the encoded value is outside its length limit,
            or the value cannot be JSON-encoded.
    """
    if not isinstance(key, str):
        raise TypeError(f"diagnostics entry {index}: key must be str, got {type(key).__name__}.")
    key = _replace_lone_surrogates(key)
    key_length = _utf16_len(key)
    if not 1 <= key_length <= _MAX_REWARD_DIAGNOSTICS_KEY_LENGTH:
        raise ValueError(
            f"diagnostics entry {index}: key length must be 1 to "
            f"{_MAX_REWARD_DIAGNOSTICS_KEY_LENGTH} UTF-16 code units; got {key_length}."
        )
    if isinstance(value, str):
        encoded = value
    else:
        try:
            encoded = json.dumps(value, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError) as e:
            # RecursionError: the value is nested too deeply to encode.
            raise ValueError(
                f"diagnostics entry {index}: value is not JSON-serializable "
                f"({type(value).__name__})."
            ) from e
    encoded = _replace_lone_surrogates(encoded)
    value_length = _utf16_len(encoded)
    if value_length > _MAX_REWARD_DIAGNOSTICS_VALUE_LENGTH:
        raise ValueError(
            f"diagnostics entry {index}: value must be at most "
            f"{_MAX_REWARD_DIAGNOSTICS_VALUE_LENGTH} UTF-16 code units; got {value_length}."
        )
    return key, encoded


def _coerce_diagnostics(diagnostics: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Validate reward diagnostics and coerce every value to a string.

    Args:
        diagnostics: Optional mapping of diagnostic names to values.

    Returns:
        A new dict of string keys to string values (empty if ``diagnostics`` is None).
        If two keys are equal after lone-surrogate replacement, only the first is
        kept, with a warning that names only the number of dropped entries.

    Raises:
        TypeError: If ``diagnostics`` is not a mapping or a key is not a string.
        ValueError: If a key, a value or the number of entries exceeds its limit,
            or a value cannot be JSON-encoded.
    """
    if diagnostics is None:
        return {}
    _check_diagnostics_container(diagnostics)
    coerced: Dict[str, str] = {}
    duplicates = 0
    for index, (key, value) in enumerate(diagnostics.items()):
        coerced_key, coerced_value = _coerce_diagnostics_entry(index, key, value)
        if not _add_first(coerced, coerced_key, coerced_value):
            duplicates += 1
    _warn_duplicate_keys(duplicates)
    return coerced


def _add_first(coerced: Dict[str, str], key: str, value: str) -> bool:
    """Add ``key`` to ``coerced`` unless it is already there; return True if added.

    Two distinct keys can become equal once their lone surrogates are replaced
    with U+FFFD. The first one in iteration order is kept, so the result is
    deterministic for a given mapping.
    """
    if key in coerced:
        return False
    coerced[key] = value
    return True


def _warn_duplicate_keys(duplicates: int) -> None:
    """Warn, by count only, about entries dropped by ``_add_first``."""
    if duplicates:
        logger.warning(
            "Dropping %d reward diagnostics entries whose keys equal an earlier key "
            "after lone-surrogate replacement; keeping the first",
            duplicates,
        )


def _sanitize_diagnostics(diagnostics: Any) -> Dict[str, str]:
    """Like ``_coerce_diagnostics``, but drop invalid input instead of raising.

    An invalid container (not a mapping, or too many entries) drops all
    diagnostics; an invalid entry drops only that entry. The warning names only
    counts and entry positions, never keys or values.
    """
    if diagnostics is None:
        return {}
    try:
        _check_diagnostics_container(diagnostics)
    except (TypeError, ValueError) as e:
        logger.warning(
            "Dropping reward diagnostics (%s): not a mapping of at most %d entries",
            type(e).__name__,
            _MAX_REWARD_DIAGNOSTICS_ENTRIES,
        )
        return {}

    coerced: Dict[str, str] = {}
    dropped: List[int] = []
    duplicates = 0
    for index, (key, value) in enumerate(diagnostics.items()):
        try:
            coerced_key, coerced_value = _coerce_diagnostics_entry(index, key, value)
        except (TypeError, ValueError):
            dropped.append(index)
        else:
            if not _add_first(coerced, coerced_key, coerced_value):
                duplicates += 1
    _warn_duplicate_keys(duplicates)
    if dropped:
        logger.warning(
            "Dropping %d of %d invalid reward diagnostics entries at positions %s",
            len(dropped),
            len(diagnostics),
            dropped,
        )
    return coerced


def _sanitize_stop_reason(stop_reason: Optional[str]) -> Optional[str]:
    """Return ``stop_reason`` if valid, else None with a warning that omits the value."""
    try:
        _validate_stop_reason(stop_reason)
    except (TypeError, ValueError):
        logger.warning("Dropping invalid stop_reason; sending the report without it")
        return None
    return stop_reason


_NAMED_PARAMETER_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)

# The optional keyword arguments report_complete() and report_error() may pass.
_OPTIONAL_PARAMETER_NAMES = ("diagnostics", "error_message", "stop_reason")


def _parameter_names(names: Any) -> str:
    """Return the known optional parameter names in ``names``, for logging.

    The names come from the fixed ``_OPTIONAL_PARAMETER_NAMES``, never from the
    caller's data, so no argument value can reach the log.
    """
    return ", ".join(name for name in _OPTIONAL_PARAMETER_NAMES if name in names)


def _accepted_kwargs(
    method: Callable[..., Any], optional: Dict[str, Any], *args: Any, **kwargs: Any
) -> Dict[str, Any]:
    """Return the subset of ``optional`` that ``method(*args, **kwargs)`` accepts.

    Lets report_complete() and report_error() work with subclasses that
    override complete_rollout() or update_reward() with the older signatures
    that lack the new parameters. The decision is made from the signature,
    before the call, so a method is never called twice for one report (a second
    call could send a duplicate request):

    * A signature that names the argument, or has ``**kwargs`` next to named
      parameters (a forwarding override), accepts it.
    * A signature that cannot be read, or that has no named parameters at all
      (e.g. ``(*args, **kwargs)`` from a decorator without ``functools.wraps``),
      gets none of them: it may be hiding an older signature.
    * If the call would still not bind with the accepted arguments, none are passed.

    Every dropped argument is named in a warning; values are never logged.
    """
    if not optional:
        return optional
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return _drop_optional(optional, "has no readable signature")
    parameters = signature.parameters.values()
    names = {p.name for p in parameters if p.kind in _NAMED_PARAMETER_KINDS}
    if not names:
        return _drop_optional(optional, "hides its signature (no named parameters)")
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        accepted = dict(optional)
    else:
        accepted = {name: value for name, value in optional.items() if name in names}
        if len(accepted) < len(optional):
            logger.warning(
                "Overridden method does not accept %s; sending the report without them",
                _parameter_names(set(optional) - set(accepted)),
            )
    if not accepted:
        return accepted
    try:
        signature.bind(*args, **kwargs, **accepted)
    except TypeError:
        return _drop_optional(accepted, "does not bind the optional arguments")
    return accepted


def _drop_optional(optional: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """Warn that the non-empty ``optional`` arguments are not passed, naming only their names."""
    logger.warning(
        "Overridden method %s; sending the report without %s",
        reason,
        _parameter_names(optional),
    )
    return {}


def _call_with_optional_kwargs(
    method: Callable[..., Any], optional: Dict[str, Any], *args: Any, **kwargs: Any
) -> None:
    """Call ``method(*args, **kwargs)`` once, plus the ``optional`` kwargs it accepts.

    Which optional kwargs are passed is decided before the call; see
    ``_accepted_kwargs``. Any error from the call, including a TypeError,
    propagates without a retry.
    """
    method(*args, **kwargs, **_accepted_kwargs(method, optional, *args, **kwargs))


def _exception_origin(error: BaseException) -> str:
    """Return "file:line" of the innermost traceback frame of ``error``.

    Lets a swallowed exception be located without logging its message, which
    may hold sensitive data. Only the file's base name is kept.
    """
    tb = error.__traceback__
    if tb is None:
        return "unknown"
    while tb.tb_next is not None:
        tb = tb.tb_next
    return f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}"


def _json_body(response: Any) -> Any:
    """Return the decoded JSON body of ``response``, or None if it has none."""
    try:
        return response.json()
    except Exception:  # pylint: disable=broad-except
        return None


def _error_code(response: Any) -> str:
    """Return the service error code of a failed response, or "unknown".

    Reads ``__type`` from a JSON body, then the ``x-amzn-ErrorType`` header, and
    keeps only the bare code (e.g. "ValidationException"), so no response text
    that may echo request data is logged.
    """
    code: Any = None
    body = _json_body(response)
    if isinstance(body, dict):
        code = body.get("__type")
    if not isinstance(code, str) or not code:
        headers = getattr(response, "headers", None) or {}
        code = headers.get("x-amzn-ErrorType")
    if not isinstance(code, str) or not code:
        return "unknown"
    code = code.split(":", 1)[0].rsplit("#", 1)[-1].strip()
    return code[:_MAX_LOGGED_ERROR_CODE_LENGTH] or "unknown"


def _error_body_message(response: Any) -> str:
    """Return the service's error ``Message`` from a JSON body, or "" if there is none.

    The service (restJson1) sends ``{"Message": "..."}``; a lower-case ``message``
    is accepted too. The result is cut to ``_MAX_KEPT_ERROR_MESSAGE_LENGTH``.
    """
    body = _json_body(response)
    if not isinstance(body, dict):
        return ""
    message = body.get("Message", body.get("message"))
    if not isinstance(message, str):
        return ""
    return message[:_MAX_KEPT_ERROR_MESSAGE_LENGTH]


def _retry_delay(attempt: int) -> float:
    """Return a full-jitter backoff delay in seconds before retry ``attempt`` (1-based).

    The delay is uniform in [0, min(max delay, base delay * 2 ** (attempt - 1))],
    so retries 1 and 2 wait at most 1 s and 2 s.
    """
    cap = min(_RETRY_MAX_DELAY_SECONDS, _RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1))
    return random.uniform(0, cap)


def _should_send_error_message(send_error_message: Any) -> bool:
    """Return True only for ``send_error_message is True``.

    A value that is not a bool keeps the error text on the host, the safe side
    for possibly sensitive text, with a warning that names only its type.
    """
    if isinstance(send_error_message, bool):
        return send_error_message
    logger.warning(
        "send_error_message must be a bool, got %s; not sending the error message",
        type(send_error_message).__name__,
    )
    return False


# AWS region names: us-east-1, us-gov-west-1, cn-north-1, eusc-de-east-1, us-isob-east-1, ...
_REGION_PATTERN = re.compile(r"^[a-z]{2,4}(?:-[a-z]+)+-[0-9]+$")
_UNSAFE_URL_CHARS = re.compile(r"[\x00-\x20\x7f\\]")
_INVALID_ENDPOINT_MESSAGE = (
    "Invalid RFT Runtime Service endpoint: expected an https URL like "
    "https://job-runtime.sagemaker.<region>.api.aws"
)
_STAGE_PATTERN = re.compile(r"^[a-z0-9-]+$")

# The service publishes ``job-runtime[.<stage>].sagemaker[-fips].<region>.<dualstack suffix>``;
# the dual-stack DNS suffix differs by partition (aws and aws-us-gov, aws-cn, aws-eusc, and
# the isolated partitions).
_RUNTIME_DNS_SUFFIXES = (
    "api.aws",
    "api.amazonwebservices.com.cn",
    "api.amazonwebservices.eu",
    "api.aws.ic.gov",
    "api.aws.scloud",
    "api.cloud-aws.adc-e.uk",
    "api.aws.hci.ic.gov",
)

_RUNTIME_HOST_PATTERN = re.compile(
    r"^job-runtime\.(?:[a-z0-9-]+\.)?sagemaker(?:-fips)?\.(?P<region>[a-z]{2,4}(?:-[a-z]+)+-[0-9]+)\."
    r"(?:" + "|".join(re.escape(suffix) for suffix in _RUNTIME_DNS_SUFFIXES) + r")$"
)


def _validate_region(region: Any) -> str:
    """Return ``region`` if it is an AWS region name, else raise ValueError.

    The region is placed in the runtime service host name and used to sign the token, so
    it must not contain characters such as ``@``, ``/`` or ``.``.
    """
    if not isinstance(region, str) or not _REGION_PATTERN.fullmatch(region):
        raise ValueError(
            "Invalid AWS region for the RFT Runtime Service: expected a name like us-west-2"
        )
    return region


def _validate_runtime_endpoint(endpoint: Any, region: Optional[str] = None) -> str:
    """Return ``endpoint`` if it is an RFT Runtime Service URL, else raise ValueError.

    The feedback client and the inference proxy send a bearer token to this URL, so it
    must be ``https://<runtime service host>`` with an optional port and trailing "/",
    and no user info, path, query or fragment. If ``region`` is given, the host's
    region must equal it: the token is signed for that region.
    """
    # urlparse silently drops tabs and newlines, so reject them (and backslashes, which
    # URL parsers disagree on) before parsing.
    if not isinstance(endpoint, str) or _UNSAFE_URL_CHARS.search(endpoint):
        raise ValueError(_INVALID_ENDPOINT_MESSAGE)
    try:
        parsed = urlparse(endpoint)
        hostname = parsed.hostname
        username, password = parsed.username, parsed.password
        _ = parsed.port  # raises ValueError on a malformed port
    except (AttributeError, TypeError, ValueError):
        hostname = username = password = None
        parsed = None
    match = _RUNTIME_HOST_PATTERN.fullmatch(hostname or "")
    if (
        parsed is None
        or username is not None
        or password is not None
        # Anything after the host (path, params, query, fragment) breaks this equality.
        or endpoint.rstrip("/") != f"https://{parsed.netloc}"
        or match is None
        or (region is not None and match.group("region") != region)
    ):
        raise ValueError(_INVALID_ENDPOINT_MESSAGE)
    return endpoint


def _build_endpoint(region: str, stage: str = "") -> str:
    """Build the RFT Runtime Service endpoint URL for a given region and stage.

    Raises:
        ValueError: If the region or stage is malformed, or the resulting URL is not a
            runtime service URL.
    """
    _validate_region(region)
    if stage and stage != "prod":
        if not _STAGE_PATTERN.fullmatch(stage):
            raise ValueError("Invalid RFT stage: expected lowercase letters, digits and hyphens")
        prefix = f"job-runtime.{stage}."
    else:
        prefix = "job-runtime."
    return _validate_runtime_endpoint(f"https://{prefix}sagemaker.{region}.api.aws")


def _runtime_region(metadata: Mapping[str, Any]) -> str:
    """Return ``metadata.region``, else ``AWS_REGION``, else ``us-west-2``.

    Raises:
        ValueError: If the region is not an AWS region name.
    """
    return _validate_region(metadata.get("region") or os.environ.get("AWS_REGION") or "us-west-2")


def _runtime_endpoint(metadata: Mapping[str, Any], region: str) -> str:
    """Return the RFT Runtime Service endpoint, without a trailing slash.

    ``RFT_RUNTIME_ENDPOINT`` (set by the operator, e.g. to a local test server) wins
    over ``metadata.endpoint`` and is used as given. ``metadata.endpoint`` comes from
    the rollout payload, so it is used only if it passes _validate_runtime_endpoint()
    for ``region``, the region the token is signed for. An invalid one is ignored
    with a warning that does not name it, and the regional endpoint
    ``https://job-runtime.sagemaker.<region>.api.aws`` (with the ``RFT_STAGE`` prefix
    for non-prod stages) is used, as it is when neither is set.

    Raises:
        ValueError: If ``RFT_STAGE`` is invalid.
    """
    env_endpoint = os.environ.get("RFT_RUNTIME_ENDPOINT")
    if env_endpoint:
        # Trusted operator configuration, like the rest of the process environment.
        return env_endpoint.rstrip("/")
    metadata_endpoint = metadata.get("endpoint")
    if metadata_endpoint:
        try:
            return _validate_runtime_endpoint(metadata_endpoint, region).rstrip("/")
        except ValueError:
            logger.warning(
                "Ignoring an invalid metadata endpoint; using the regional RFT Runtime "
                "Service endpoint"
            )
    return _build_endpoint(region, os.environ.get("RFT_STAGE", ""))


class RolloutFeedbackClient:
    """Client for reporting rollout completion to the RFT Runtime Service.

    Calls the runtime service's ``/complete-rollout`` and ``/update-reward``
    APIs using bearer token auth.

    Optional diagnostics can be attached to both calls:

    * ``stop_reason`` (``/complete-rollout``): why the rollout ended; one of
      "agent_done", "simulated_user_done" (the user simulator ended the
      conversation), "max_turns", "timeout" or "error".
    * ``error_message`` (``/complete-rollout``, failed rollouts only):
      truncated to 16384 UTF-16 code units. It is sent off the host to the
      service, which models it as sensitive, sanitizes it, keeps at most 2048
      characters and stores them in S3 encrypted under the job's KMS key; this
      client never logs it. With a status other than "failed" a non-empty
      message is dropped with a warning (naming only its length) and the
      completion is still sent. report_error() sends the error
      text by default; pass ``send_error_message=False`` to keep it on the host.
    * ``diagnostics`` (``/update-reward``): up to 50 entries with string keys of
      1 to 128 UTF-16 code units. Non-string values are JSON-encoded, and every
      value must be at most 1024 UTF-16 code units after encoding. Keys and
      values are never logged.

    Lengths are counted in UTF-16 code units, as the service counts them, so a
    character outside the Basic Multilingual Plane (e.g. an emoji) counts as two.
    Lone surrogates in ``error_message`` and in diagnostics keys and
    values are replaced with U+FFFD (a split surrogate pair is joined) before
    the lengths are checked.
    Optional fields that are unset (None) or empty are omitted from the request.

    complete_rollout() and update_reward() raise on invalid optional input.
    report_complete() and report_error() instead drop the invalid optional
    input with a warning and still send the core report, and report_error()
    never raises an ``Exception``.

    Requests go to ``RFT_RUNTIME_ENDPOINT`` if set, else to the rollout's
    ``metadata.endpoint``, else to the regional endpoint
    ``https://job-runtime.sagemaker.<region>.api.aws``. ``RFT_RUNTIME_ENDPOINT`` is
    operator configuration and is used as given. ``metadata.endpoint`` comes from the
    payload, so it must be an https URL on the RFT Runtime Service host for the
    token's region, with no user info, path, query or fragment; otherwise it is
    ignored with a warning. An invalid ``RFT_STAGE`` or region raises ValueError.

    Each request is retried on HTTP 429, 500, 502, 503 and 504 and on transport
    errors, at most 3 attempts within 60 s (honoring ``Retry-After`` in seconds).
    An error response raises RolloutFeedbackHTTPError, a ``requests.HTTPError``
    with ``status_code``, ``error_code`` and ``error_message``; a redirect (3xx) is
    an error too, and is neither followed nor retried. A trajectory that
    is not found (404), or already in a terminal status (failed, processed or
    reward_received) that cannot move to the requested one, is skipped with a
    warning; the same rejection for a trajectory still "registered" raises. A
    "ready" completion on a trajectory that is already failed raises: the
    service rejects it with a 400 so the agent learns of the failure.

    The methods block while they send. From async code, run them in a worker
    thread, e.g. ``await asyncio.to_thread(feedback.report_complete, reward)``;
    ``sagemaker_rft_handler`` does this for async handlers.

    Example::

        feedback = RolloutFeedbackClient(metadata)
        feedback.report_complete(
            reward=0.95, stop_reason="agent_done", diagnostics={"num_turns": 3}
        )
    """

    def __init__(self, metadata: dict[str, Any] | RolloutMetadata) -> None:
        """Create a client for the rollout described by ``metadata``.

        Raises:
            TypeError: If ``metadata`` is neither a dict nor a RolloutMetadata.
            ValueError: If the region or ``RFT_STAGE`` is invalid.
        """
        if isinstance(metadata, RolloutMetadata):
            metadata = metadata.model_dump()
        elif not isinstance(metadata, dict):
            raise TypeError(
                f"metadata must be a dict or RolloutMetadata, got {type(metadata).__name__}."
            )

        self._region = _runtime_region(metadata)
        self._endpoint = _runtime_endpoint(metadata, self._region)
        self._job_arn = metadata.get("job_arn") or metadata.get("jobArn") or ""
        self._trajectory_id = (
            metadata.get("trajectory_id")
            or metadata.get("trajectoryId")
            or metadata.get("rolloutId")
            or ""
        )
        self._metadata = metadata

    def complete_rollout(
        self,
        status: str = "ready",
        stop_reason: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Report trajectory completion to the runtime service.

        Arguments are validated before anything else, so invalid values raise
        even when the metadata has no trajectory_id. A non-empty
        ``error_message`` with a non-failed status is likewise dropped
        (with its warning) before the trajectory_id check. A direct call raises on
        invalid input; report_complete() and report_error() validate their
        input first and only pass valid values here.

        Args:
            status: Target status - "ready" for success, "failed" for errors.
            stop_reason: Optional reason the rollout ended. One of "agent_done",
                "simulated_user_done" (the user simulator ended the
                conversation), "max_turns", "timeout" or "error". Sent as
                ``StopReason`` only when not None.
            error_message: Optional error text for a failed rollout. It is
                only sent when ``status`` is "failed": with any other status a
                non-empty message is dropped with a warning that gives only its
                length in UTF-16 code units and the status, and the completion
                is still sent without it. An empty message is omitted with any
                status. Truncated to at most 16384 UTF-16 code units without
                splitting a character and sent as ``ErrorMessage`` only
                when non-empty. Lone surrogates are replaced with U+FFFD before
                truncation. The text is sent off the host to the service,
                which models it as sensitive and stores it encrypted under the
                job's KMS key; it is never logged.

        The request carries a fresh ``ClientToken`` (a UUID4) that every retry of
        it reuses. The service records the token for auditing only; it does not
        deduplicate on it. Retrying is still safe because the service treats a
        repeated completion with the same status and stop reason as already done.
        Throttling (429), 500, 502, 503, 504 and transport errors are retried
        within an overall deadline; see _bearer_post().

        A 404 (trajectory not found) and the service's rejection of a status
        transition from a terminal status (e.g. the trajectory is already
        processed) are logged as warnings and not raised; any other error response raises
        RolloutFeedbackHTTPError, a subclass of ``requests.HTTPError``. That
        includes a "ready" completion on a failed trajectory, which the service
        rejects with a 400 that names the failure.

        Raises:
            ValueError: If ``stop_reason`` is neither None nor an allowed string
                value.
            TypeError: If ``error_message`` is neither None nor a string.
        """
        _validate_completion_args(stop_reason, error_message)
        error_message = _normalize_error_message(status, error_message)

        if not self._trajectory_id:
            logger.warning("No trajectory_id in metadata; skipping complete_rollout")
            return

        body: Dict[str, Any] = {
            "JobArn": self._job_arn,
            "TrajectoryId": self._trajectory_id,
            "Status": status,
            # One token per logical call, reused by every retry of the request.
            "ClientToken": str(uuid.uuid4()),
        }
        if stop_reason is not None:
            body["StopReason"] = stop_reason
        # An empty message carries no error text, so it is omitted like an unset one.
        if error_message:
            body["ErrorMessage"] = error_message

        logger.info(
            "CompleteRollout: trajectory_id=%s status=%s stop_reason=%s error_message_length=%d",
            self._trajectory_id,
            status,
            stop_reason,
            _utf16_len(error_message),
        )
        self._post_lifecycle("CompleteRollout", "/complete-rollout", body)

    def update_reward(
        self,
        reward: Union[float, List[float]],
        diagnostics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Report reward(s) to the runtime service.

        Diagnostics are validated before anything else, so invalid values raise
        even when the metadata has no trajectory_id. A direct call raises on
        invalid diagnostics; report_complete() drops invalid diagnostics first
        and only passes valid ones here.

        Args:
            reward: A single float or list of floats for per-turn rewards.
            diagnostics: Optional mapping of up to 50 entries describing how the
                reward was computed. Keys must be strings of 1 to 128 UTF-16 code
                units. String values are sent as is; other values are encoded
                with ``json.dumps(allow_nan=False, ensure_ascii=False)``. Each
                value must be at most 1024 UTF-16 code units after encoding.
                Sent as ``Diagnostics`` only when non-empty. Keys and
                values are never logged, and error messages name an invalid
                entry by its position.

        The request carries a fresh ``ClientToken`` (a UUID4) that every retry of
        it reuses. The service records the token for auditing only; it does not
        deduplicate on it. Retrying is still safe because the service writes the
        rewards by turn index and replaces the stored diagnostics, so a repeated
        request leaves the same result. Throttling (429), 500, 502, 503, 504 and
        transport errors are retried within an overall deadline; see _bearer_post().

        A 404 (trajectory not found) and the service's rejection of a status
        transition from a terminal status (e.g. a reward for a failed or
        processed trajectory) are logged as warnings and not raised; any other error response raises
        RolloutFeedbackHTTPError, a subclass of ``requests.HTTPError``.

        Raises:
            TypeError: If ``diagnostics`` is not a mapping or has a non-string key.
            ValueError: If ``diagnostics`` exceeds a limit or has a value that
                cannot be JSON-encoded (including NaN and infinity).
        """
        rewards = [reward] if isinstance(reward, (int, float)) else list(reward)
        coerced_diagnostics = _coerce_diagnostics(diagnostics)

        if not self._trajectory_id:
            logger.warning("No trajectory_id in metadata; skipping update_reward")
            return

        body: Dict[str, Any] = {
            "JobArn": self._job_arn,
            "TrajectoryId": self._trajectory_id,
            "Rewards": rewards,
            # One token per logical call, reused by every retry of the request.
            "ClientToken": str(uuid.uuid4()),
        }
        if coerced_diagnostics:
            body["Diagnostics"] = coerced_diagnostics

        logger.info(
            "UpdateReward: trajectory_id=%s rewards=%s diagnostics_count=%d",
            self._trajectory_id,
            rewards,
            len(coerced_diagnostics),
        )
        self._post_lifecycle("UpdateReward", "/update-reward", body)

    def report_complete(
        self,
        reward: Union[float, List[float]],
        stop_reason: Optional[str] = None,
        diagnostics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Complete the trajectory and report reward(s).

        Convenience method that calls complete_rollout() then update_reward().
        Invalid optional input does not block the report: an invalid
        ``stop_reason`` is dropped, and invalid ``diagnostics`` (or invalid
        entries of it) are dropped, each with a warning that names only counts
        and positions. The completion and reward are still sent.

        The new keyword arguments are passed to complete_rollout() and
        update_reward() only when set, and only if an overriding method accepts
        them, so subclasses written for the older signatures keep working. This
        is decided from the override's signature before it is called, and each
        method is called exactly once: an override whose signature is hidden
        (e.g. ``(*args, **kwargs)`` from a decorator without ``functools.wraps``)
        gets none of the new arguments, with a warning naming them.

        Args:
            reward: The computed reward(s) for this rollout.
            stop_reason: Optional reason the rollout ended; see complete_rollout().
            diagnostics: Optional reward diagnostics; see update_reward().

        Raises:
            Exception: Errors from sending the requests propagate as before,
                after the retries of _bearer_post() are exhausted.
        """
        completion_kwargs: Dict[str, Any] = {}
        valid_stop_reason = _sanitize_stop_reason(stop_reason)
        if valid_stop_reason is not None:
            completion_kwargs["stop_reason"] = valid_stop_reason
        reward_kwargs: Dict[str, Any] = {}
        valid_diagnostics = _sanitize_diagnostics(diagnostics)
        if valid_diagnostics:
            reward_kwargs["diagnostics"] = valid_diagnostics

        _call_with_optional_kwargs(self.complete_rollout, completion_kwargs, status="ready")
        _call_with_optional_kwargs(self.update_reward, reward_kwargs, reward)

    def report_error(
        self,
        error: str,
        reward: Optional[float] = None,
        stop_reason: Optional[str] = "error",
        send_error_message: bool = True,
    ) -> None:
        """Report a rollout error, marking the trajectory as failed.

        By default the error text is sent to the service as ``ErrorMessage``
        (truncated to 16384 UTF-16 code units, omitted if empty), so exception
        text leaves the host. The service models the field as sensitive and
        stores it in S3 encrypted under the job's KMS key; this client never
        logs it. Pass
        ``send_error_message=False`` to keep the text on the host: the
        trajectory is still marked failed with its ``StopReason``, but no
        ``ErrorMessage`` is sent.

        Only the failed completion is sent, never a reward: the service rejects
        a reward for a failed trajectory, and a reward sent while the completion
        did not land would mark the failed rollout as rewarded.

        This method does not raise ``Exception`` subclasses: an invalid
        ``stop_reason`` is dropped with a warning, and a failure of the request
        is logged at ERROR level (by exception type and the file:line where it
        was raised, never its message). ``BaseException`` subclasses such as
        KeyboardInterrupt still propagate.

        Args:
            error: Error description.
            reward: Ignored, with a warning if set; kept so existing calls work.
            stop_reason: Reason the rollout ended (defaults to "error"); see
                complete_rollout(). Pass None to omit it.
            send_error_message: Whether to send the error text as
                ``ErrorMessage`` (default True). Only ``True`` sends it: any other
                value keeps the text on the host and logs a warning if it is not
                a bool.
        """
        # Callers may pass a non-string error (e.g. a handler's raw "error" field);
        # keep accepting it as before: None sends no message, anything else is str()-ed.
        try:
            message = None if error is None else str(error)
        except Exception as e:  # pylint: disable=broad-except
            logger.warning(
                "Could not convert the error to text (%s); sending none", type(e).__name__
            )
            message = None
        logger.error(
            "Rollout error: trajectory_id=%s error_length=%d",
            self._trajectory_id,
            _utf16_len(message or ""),
        )

        completion_kwargs: Dict[str, Any] = {}
        valid_stop_reason = _sanitize_stop_reason(stop_reason)
        if valid_stop_reason is not None:
            completion_kwargs["stop_reason"] = valid_stop_reason
        if message and _should_send_error_message(send_error_message):
            completion_kwargs["error_message"] = message
        if reward is not None:
            logger.warning(
                "report_error: reward is not sent; the service rejects rewards for a "
                "failed trajectory"
            )
        try:
            _call_with_optional_kwargs(self.complete_rollout, completion_kwargs, status="failed")
        except Exception as e:  # pylint: disable=broad-except
            logger.error(
                "report_error: complete_rollout failed for trajectory %s (%s at %s)",
                self._trajectory_id,
                type(e).__name__,
                _exception_origin(e),
            )

    def _post_lifecycle(self, operation: str, path: str, body: Dict[str, Any]) -> None:
        """POST ``body`` to ``path``, skipping a trajectory that is gone or already final.

        A 404 response (the trajectory is not found) and the service's "invalid
        status transition" rejection from a terminal status (failed, processed or
        reward_received) are logged as warnings and not raised. They are
        recognized from the typed RolloutFeedbackHTTPError (status, error code,
        message start and current status), never from the exception text. Every other error propagates.
        """
        try:
            # Keep the default ensure_ascii=True; see _replace_lone_surrogates().
            self._bearer_post(path, json.dumps(body))
        except RolloutFeedbackHTTPError as e:
            if _is_not_found_error(e):
                logger.warning("%s 404: trajectory %s not found", operation, self._trajectory_id)
            elif _is_already_processed_error(e):
                logger.warning(
                    "%s: trajectory %s already in terminal status, skipping",
                    operation,
                    self._trajectory_id,
                )
            else:
                raise

    def _bearer_post(self, path: str, body: str) -> None:
        """Send a bearer-token-authenticated POST to the runtime service.

        Makes up to ``_MAX_ATTEMPTS`` (3) attempts, each with a fresh token and
        the same ``body``, within an overall deadline of
        ``_REQUEST_DEADLINE_SECONDS`` (60 s) from the first attempt. Each attempt
        uses a (connect, read) timeout of (5 s, 25 s), cut to the time left.

        Redirects are not followed. Only HTTP 429, 500, 502, 503 and 504 and a
        ConnectionError or Timeout from the request are retried. Before a retry it
        waits the response's ``Retry-After`` (delay-seconds form only; the HTTP-date
        form is ignored) or else a full-jitter backoff of at most 1 s and then 2 s,
        cut so at least ``_MIN_ATTEMPT_SECONDS`` of the deadline is left for the
        next attempt. If less than that is left, or the ``Retry-After`` does not
        fit before the deadline, it does not retry. Any other status (a 3xx
        included), and any token failure, fails at once.

        When it stops, the last error is raised: a RolloutFeedbackHTTPError (a
        ``requests.HTTPError``) for an error status, or the transport error
        itself. Logs name only the path, attempt, status or exception type.
        """
        url = f"{self._endpoint}{path}"
        deadline = time.monotonic() + _REQUEST_DEADLINE_SECONDS
        # Every final attempt returns or raises, so the loop never exits normally.
        for attempt in range(1, _MAX_ATTEMPTS + 1):  # pragma: no branch
            try:
                token = generate_token(region=self._region)
            except Exception as e:
                logger.warning("Failed %s: error_type=%s", path, type(e).__name__)
                raise
            try:
                response = req_lib.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {token}",
                    },
                    data=body,
                    timeout=_attempt_timeout(deadline),
                    # A redirect would carry the bearer token elsewhere; _check_response fails it.
                    allow_redirects=False,
                )
            except (req_lib.exceptions.ConnectionError, req_lib.exceptions.Timeout) as e:
                delay = _next_retry_delay(path, attempt, deadline, None)
                if delay is not None:
                    self._wait_before_retry(path, attempt, f"error_type={type(e).__name__}", delay)
                    continue
                logger.warning("Failed %s: error_type=%s", path, type(e).__name__)
                raise
            except Exception as e:
                logger.warning("Failed %s: error_type=%s", path, type(e).__name__)
                raise
            if response.status_code in _RETRYABLE_STATUS_CODES:
                delay = _next_retry_delay(path, attempt, deadline, _retry_after_seconds(response))
                if delay is not None:
                    response.close()
                    self._wait_before_retry(path, attempt, f"status={response.status_code}", delay)
                    continue
            self._check_response(path, response)
            return

    @staticmethod
    def _wait_before_retry(path: str, attempt: int, reason: str, delay: float) -> None:
        """Log a retry by path, attempt and status or exception type, then wait ``delay``."""
        logger.warning("Retrying %s: attempt=%d/%d %s", path, attempt, _MAX_ATTEMPTS, reason)
        time.sleep(delay)

    @staticmethod
    def _check_response(path: str, response: Any) -> None:
        """Raise RolloutFeedbackHTTPError for a non-2xx response, logging only status and code.

        A 2xx status returns normally; a status other than 200 is still logged. A
        redirect (3xx), which ``raise_for_status()`` accepts, is raised as well.
        """
        if response.status_code != 200:
            # Log only the error code: the response text may echo request data.
            logger.warning(
                "Failed %s: status=%s error_code=%s",
                path,
                response.status_code,
                _error_code(response),
            )
        try:
            response.raise_for_status()
            if not 200 <= response.status_code < 300:
                raise req_lib.HTTPError(
                    f"{response.status_code} Redirect not followed", response=response
                )
        except req_lib.HTTPError as e:
            # Log only the exception type: its text may carry request or service details.
            # The typed error keeps the detail for callers that need it.
            error = RolloutFeedbackHTTPError.from_response(str(e), response)
            logger.warning("Failed %s: error_type=%s", path, type(error).__name__)
            raise error from None
        except Exception as e:
            logger.warning("Failed %s: error_type=%s", path, type(e).__name__)
            raise


def _attempt_timeout(deadline: float) -> Tuple[float, float]:
    """Return the (connect, read) timeout of an attempt, cut to the time left before ``deadline``.

    Never below ``_MIN_ATTEMPT_SECONDS``, so an attempt always gets a positive timeout.
    """
    left = max(deadline - time.monotonic(), _MIN_ATTEMPT_SECONDS)
    return min(_CONNECT_TIMEOUT_SECONDS, left), min(_READ_TIMEOUT_SECONDS, left)


def _retry_after_seconds(response: Any) -> Optional[float]:
    """Return the ``Retry-After`` header of ``response`` in seconds, or None.

    Only the delay-seconds form (a non-negative integer) is read; the HTTP-date
    form, or any other value, is ignored.
    """
    headers = getattr(response, "headers", None) or {}
    value = headers.get("Retry-After")
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not (value.isascii() and value.isdigit()):
        return None
    return float(value)


def _next_retry_delay(
    path: str, attempt: int, deadline: float, retry_after: Optional[float]
) -> Optional[float]:
    """Return how long to wait before retrying after ``attempt``, or None to stop.

    Stops after the last attempt, when less than ``_MIN_ATTEMPT_SECONDS`` of the
    deadline would be left for the next attempt, or when ``retry_after`` does not
    fit in that budget (the server said a sooner retry fails); both are logged by
    path only. The wait is ``retry_after`` if given, else the jittered backoff cut
    so the next attempt still starts with at least ``_MIN_ATTEMPT_SECONDS`` left.
    """
    if attempt >= _MAX_ATTEMPTS:
        return None
    budget = deadline - time.monotonic() - _MIN_ATTEMPT_SECONDS
    if budget <= 0:
        logger.warning(
            "Not retrying %s: the %ds request deadline is reached",
            path,
            _REQUEST_DEADLINE_SECONDS,
        )
        return None
    if retry_after is None:
        return min(_retry_delay(attempt), budget)
    if retry_after > budget:
        logger.warning("Not retrying %s: Retry-After is past the request deadline", path)
        return None
    return retry_after
