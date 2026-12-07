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
"""Telemetry module for SageMaker Python SDK to collect usage data and metrics."""

from __future__ import absolute_import
import atexit
import contextlib
import contextvars
import logging
import os
import platform
import re
import sys
import threading
from time import perf_counter
from typing import List, Optional
import functools
import requests
from urllib.parse import quote

import boto3
from botocore.exceptions import (
    ParamValidationError,
    NoCredentialsError,
    PartialCredentialsError,
    ConnectTimeoutError,
    ReadTimeoutError,
    EndpointConnectionError,
    ConnectionClosedError,
    NoRegionError,
)
from sagemaker.core.apiutils._boto_functions import to_lower_camel_case
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.telemetry.attribution import _CREATED_BY_ENV_VAR
from sagemaker.core.telemetry.resource_creation import get_resource_arn
from sagemaker.core.common_utils import resolve_value_from_config
from sagemaker.core.config.config_schema import TELEMETRY_OPT_OUT_PATH
from sagemaker.core.telemetry.constants import (
    Feature,
    Status,
    Region,
    DEFAULT_AWS_REGION,
)
from sagemaker.core.user_agent import SDK_VERSION, process_studio_metadata_file

logger = logging.getLogger(__name__)

OS_NAME = platform.system() or "UnresolvedOS"
OS_VERSION = platform.release() or "UnresolvedOSVersion"
OS_NAME_VERSION = "{}/{}".format(OS_NAME, OS_VERSION)
PYTHON_VERSION = "{}.{}.{}".format(
    sys.version_info.major, sys.version_info.minor, sys.version_info.micro
)

TELEMETRY_OPT_OUT_MESSAGING = (
    "SageMaker Python SDK will collect telemetry to help us better understand our user's needs, "
    "diagnose issues, and deliver additional features.\n"
    "To opt out of telemetry, please disable via TelemetryOptOut parameter in SDK defaults config. "
    "For more information, refer to https://sagemaker.readthedocs.io/en/stable/overview.html"
    "#configuring-and-using-defaults-with-the-sagemaker-python-sdk."
)
_telemetry_msg_shown = False

# An AWS account ID is exactly 12 ASCII digits. ``\d`` would also match other
# Unicode digits, such as Arabic-Indic numerals.
_ACCOUNT_ID_PATTERN = re.compile(r"[0-9]{12}")

# Seconds to wait for the telemetry endpoint before giving up on an event.
TELEMETRY_REQUEST_TIMEOUT = 2

# Default total seconds to wait at interpreter exit for pending telemetry sends.
# Overridable with the SAGEMAKER_TELEMETRY_EXIT_TIMEOUT environment variable;
# 0 disables the wait.
TELEMETRY_EXIT_TIMEOUT = 2
TELEMETRY_EXIT_TIMEOUT_ENV_VAR = "SAGEMAKER_TELEMETRY_EXIT_TIMEOUT"

_pending_sends = set()
_pending_sends_lock = threading.Lock()


def _reset_pending_sends_after_fork():
    """Give a forked child its own lock and an empty pending set.

    The parent's send threads do not exist in the child, and the inherited lock
    may have been held by one of them at the moment of the fork.
    """
    global _pending_sends, _pending_sends_lock  # pylint: disable=W0603
    _pending_sends = set()
    _pending_sends_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pending_sends_after_fork)

# Telemetry must never sit in the caller's critical path, so every event is sent
# from a daemon thread. A slow or unreachable telemetry endpoint (for example from
# inside a VPC with no route to it) can no longer stall the SDK call the customer
# actually made. One thread is started per event.
#
# Daemon threads are killed when the interpreter exits, so a short-lived script
# that ends right after a decorated call would lose that event. An ``atexit``
# handler therefore waits for pending sends, bounded in total by
# TELEMETRY_EXIT_TIMEOUT seconds, so a hung endpoint can delay exit by at most
# that long.
#
# Special case worth calling out: Feature Store ingestion is decorated at more than
# one level (``ingest_dataframe`` and ``IngestionManagerPandas.run``), so a single
# user call can emit several events. Sending them serially on the caller's thread is
# what turned an ingest that the service finished in under a second into a
# multi-minute wait, which is why the send is moved off that thread here rather than
# only having its timeout tightened.

FEATURE_TO_CODE = {
    str(Feature.SDK_DEFAULTS): 11,
    str(Feature.LOCAL_MODE): 12,
    str(Feature.REMOTE_FUNCTION): 13,
    str(Feature.MODEL_TRAINER): 14,
    str(Feature.MODEL_CUSTOMIZATION): 15,
    str(Feature.MLOPS): 16,
    str(Feature.FEATURE_STORE): 17,
    str(Feature.PROCESSING): 18,
    str(Feature.MODEL_CUSTOMIZATION_NOVA): 19,
    str(Feature.MODEL_CUSTOMIZATION_OSS): 20,
    str(Feature.INFERENCE_RECOMMENDER): 21,
    str(Feature.DATA_PREPARATION): 22,
    str(Feature.PROMPT_OPTIMIZATION): 24,
    str(Feature.HYPERPARAMETER_OPTIMIZATION): 26,
}

# Features whose exception messages can carry customer data (for prompt
# optimization: dataset rows, prompt text, rubric text; for hyperparameter
# optimization: S3 URIs, ARNs, account IDs). Their failure events send a fixed
# rule id -- the exception's ``telemetry_rule`` when the raising code set one,
# else the exception class name -- never ``str(exception)``.
_REDACTED_FAILURE_FEATURES = frozenset(
    {str(Feature.PROMPT_OPTIMIZATION), str(Feature.HYPERPARAMETER_OPTIMIZATION)}
)


def _failure_reason(feature, e: Exception) -> str:
    """The ``x-failureReason`` sent for ``e``: its message, or a rule id when redacted."""
    if str(feature) in _REDACTED_FAILURE_FEATURES:
        return str(getattr(e, "telemetry_rule", None) or e.__class__.__name__)
    return str(e)


STATUS_TO_CODE = {
    str(Status.SUCCESS): 1,
    str(Status.FAILURE): 0,
}

# Set while an SDK component calls another decorated SDK call only to build
# something (for example prompt optimization rendering an eval step's request
# under a PipelineSession). The outer call already sends its own event; the inner
# one would be counted as a real use of a different feature.
_SUPPRESSED = contextvars.ContextVar("sagemaker_telemetry_suppressed", default=False)


@contextlib.contextmanager
def _suppress_telemetry():
    """Send no telemetry event for decorated calls made inside this block."""
    token = _SUPPRESSED.set(True)
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


# Exception type to error category mapping
# Botocore exceptions: https://github.com/boto/botocore/blob/develop/botocore/exceptions.py
# Python built-in exceptions: https://docs.python.org/3/library/exceptions.html
_EXCEPTION_TYPE_MAP = {
    "validation_error": (ParamValidationError, NoRegionError, ValueError, TypeError),
    "auth_error": (NoCredentialsError, PartialCredentialsError),
    "timeout_error": (ConnectTimeoutError, ReadTimeoutError, TimeoutError),
    "network_error": (EndpointConnectionError, ConnectionClosedError, ConnectionError, OSError),
}

# HTTP status code to error category mapping
# Reference: https://docs.aws.amazon.com/boto3/latest/guide/error-handling.html
_HTTP_STATUS_MAP = {
    400: "validation_error",
    401: "auth_error",
    403: "auth_error",
    404: "resource_not_found",
    408: "timeout_error",
    429: "throttling_error",
}


def _classify_error(e: Exception) -> str:
    """Classify an exception into an actionable error category.

    Classification priority:
    1. Exception type matching (botocore + Python built-ins)
    2. HTTP status code from AWS service response
    3. Fallback to exception class name
    """
    # 1. Classify by exception type
    # Botocore static exceptions: https://github.com/boto/botocore/blob/develop/botocore/exceptions.py
    # Python built-in exceptions: https://docs.python.org/3/library/exceptions.html
    for category, exception_types in _EXCEPTION_TYPE_MAP.items():
        if isinstance(e, exception_types):
            return category

    # 2. Classify by HTTP status code from AWS service response
    # Reference: https://docs.aws.amazon.com/boto3/latest/guide/error-handling.html
    http_status = 0
    if hasattr(e, "response") and isinstance(e.response, dict):
        http_status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)

    if http_status in _HTTP_STATUS_MAP:
        return _HTTP_STATUS_MAP[http_status]
    if 500 <= http_status < 600:
        return "service_error"

    return e.__class__.__name__.lower()


class TelemetryParamType:
    """Constants for telemetry parameter extraction types.

    Used in the `telemetry_params` list passed to @_telemetry_emitter decorator.
    Each entry in telemetry_params is a tuple of (name, type) or (name, type, value).

    To add a new telemetry signal to any class:
    1. Identify what you want to track (instance attribute, method return, or kwarg).
    2. Pick the appropriate type constant below.
    3. Add a tuple to the `telemetry_params` list on the decorator.

    Example:
        @_telemetry_emitter(
            feature=Feature.MODEL_CUSTOMIZATION,
            func_name="MyClass.my_method",
            telemetry_params=[
                ("model_name", TelemetryParamType.ATTR_VALUE),       # emits x-modelName=<value>
                ("networking", TelemetryParamType.ATTR_EXISTS),       # emits x-hasNetworking=true/false
                ("_is_fine_tuned", TelemetryParamType.ATTR_CALL),    # emits x-isFineTuned=True/False
                ("instance_type", TelemetryParamType.KWARG_VALUE),   # emits x-instanceType=<kwarg value>
                ("kms_key_id", TelemetryParamType.KWARG_EXISTS),     # emits x-hasKmsKeyId=true/false
            ],
        )
    """

    # Reads self.<name> and emits the actual value.
    # Use for: model names, training types, modes — values useful for analytics.
    # Emits nothing if the attribute is None.
    ATTR_VALUE = "attr_value"

    # Reads self.<name> and emits true/false based on whether it's set (not None).
    # Use for: sensitive configs (KMS, VPC, MLflow) where you only need to know
    # if the customer configured it, without exposing the actual value.
    ATTR_EXISTS = "attr_exists"

    # Calls self.<name>() and emits the return value.
    # Use for: computed/derived values like _is_model_customization(), _is_nova_model().
    # Emits nothing if the method returns None.
    ATTR_CALL = "attr_call"

    # Reads kwargs[<name>] from the decorated method's keyword arguments and emits the value.
    # Use for: method parameters not stored on self (e.g., instance_type passed to deploy()).
    # Emits nothing if the kwarg is None or not provided.
    KWARG_VALUE = "kwarg_value"

    # Reads kwargs[<name>] and emits true/false based on whether it's provided and truthy.
    # Use for: optional method parameters where you only need presence info
    # (e.g., update_endpoint, imported_model_kms_key_id).
    KWARG_EXISTS = "kwarg_exists"

    # Reads type(self.<name>).__name__ and emits the class name of the attribute.
    # Use for: polymorphic attributes where the subclass determines the code path
    # (e.g., compute → "HyperPodCompute"/"TrainingJobCompute", distributed → "Torchrun"/"MPI").
    # Emits nothing if the attribute is None.
    ATTR_TYPE = "attr_type"


def _extract_telemetry_params(instance, kwargs, telemetry_params=None) -> str:
    """Extract telemetry params from instance/kwargs based on telemetry_params list.

    Args:
        instance: The class instance (args[0]).
        kwargs: The kwargs dict from the decorated function call.
        telemetry_params: List of tuples defining what to extract.
            - ("attr_name", ATTR_VALUE) → emit self.attr value
            - ("attr_name", ATTR_EXISTS) → emit true/false
            - ("method_name", ATTR_CALL) → call self.method(), emit return value
            - ("kwarg_name", KWARG_VALUE) → emit kwargs value
            - ("kwarg_name", KWARG_EXISTS) → emit true/false
            - ("attr_name", ATTR_TYPE) → emit type(self.attr).__name__

    Returns:
        str: URL query params string.
    """
    if not telemetry_params:
        return ""
    parts = []
    T = TelemetryParamType
    for param in telemetry_params:
        name, kind = param[0], param[1]
        key = to_lower_camel_case(name.lstrip("_"))
        if kind == T.ATTR_VALUE:
            value = getattr(instance, name, None)
            if value is not None:
                parts.append(f"&x-{key}={value}")
        elif kind == T.ATTR_EXISTS:
            value = getattr(instance, name, None)
            parts.append(f"&x-has{key[0].upper()}{key[1:]}={'true' if value else 'false'}")
        elif kind == T.ATTR_CALL:
            method = getattr(instance, name, None)
            if callable(method):
                try:
                    value = method()
                except Exception:
                    value = None
                if value is not None:
                    parts.append(f"&x-{key}={value}")
        elif kind == T.KWARG_VALUE:
            value = kwargs.get(name) if kwargs else None
            if value is not None:
                parts.append(f"&x-{key}={value}")
        elif kind == T.KWARG_EXISTS:
            value = kwargs.get(name) if kwargs else None
            parts.append(f"&x-has{key[0].upper()}{key[1:]}={'true' if value else 'false'}")
        elif kind == T.ATTR_TYPE:
            value = getattr(instance, name, None)
            if value is not None:
                parts.append(f"&x-{key}Type={type(value).__name__}")
    return "".join(parts)


def _telemetry_emitter(feature: str, func_name: str, telemetry_params=None):
    """Telemetry Emitter

    Decorator to emit telemetry logs for SageMaker Python SDK functions. This class needs
    sagemaker_session object as a member. Default session object is a pysdk v2 Session object
    in this repo. When collecting telemetry for classes using sagemaker-core Session object,
    we should be aware of its differences, such as sagemaker_session.sagemaker_config does not
    exist in new Session class.

    Args:
        feature: The Feature enum value for this telemetry event.
        func_name: Human-readable function name for tracking.
        telemetry_params: Optional list of tuples defining granular params to extract.
            See TelemetryParamType for available types.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if _SUPPRESSED.get():
                return func(*args, **kwargs)
            sagemaker_session = None
            if len(args) > 0 and hasattr(args[0], "sagemaker_session"):
                # Get the sagemaker_session from the instance method args
                sagemaker_session = args[0].sagemaker_session
            elif len(args) > 0 and hasattr(args[0], "_sagemaker_session"):
                # Get the sagemaker_session from the instance method args (private attribute)
                sagemaker_session = args[0]._sagemaker_session
            elif feature == Feature.REMOTE_FUNCTION:
                # Get the sagemaker_session from the function keyword arguments for remote function
                sagemaker_session = kwargs.get(
                    "sagemaker_session", _get_default_sagemaker_session()
                )

            # Fallback: check kwargs for sagemaker_session (e.g., classmethods where
            # args[0] is the class and the session is passed as a keyword argument)
            if not sagemaker_session:
                sagemaker_session = kwargs.get("sagemaker_session") or _session_from_boto_session(
                    kwargs.get("session")
                )
            if not sagemaker_session:
                sagemaker_session = _get_default_sagemaker_session()

            if sagemaker_session:
                global _telemetry_msg_shown
                logger.debug("sagemaker_session found, preparing to emit telemetry...")
                response = None
                caught_ex = None
                studio_app_type = process_studio_metadata_file()

                # Check if telemetry is opted out
                telemetry_opt_out_flag = resolve_value_from_config(
                    direct_input=None,
                    config_path=TELEMETRY_OPT_OUT_PATH,
                    default_value=False,
                    sagemaker_session=sagemaker_session,
                )
                logger.debug("TelemetryOptOut flag is set to: %s", telemetry_opt_out_flag)

                if not telemetry_opt_out_flag and not _telemetry_msg_shown:
                    logger.info(TELEMETRY_OPT_OUT_MESSAGING)
                    _telemetry_msg_shown = True

                # Construct the feature list to track feature combinations
                feature_list: List[int] = [FEATURE_TO_CODE[str(feature)]]

                # For MODEL_CUSTOMIZATION, append NOVA or OSS sub-feature
                # based on the instance's _is_nova_model_for_telemetry() method
                if feature == Feature.MODEL_CUSTOMIZATION and len(args) > 0:
                    instance = args[0]
                    try:
                        if hasattr(instance, "_is_nova_model_for_telemetry"):
                            if instance._is_nova_model_for_telemetry():
                                feature_list.append(
                                    FEATURE_TO_CODE[str(Feature.MODEL_CUSTOMIZATION_NOVA)]
                                )
                            else:
                                feature_list.append(
                                    FEATURE_TO_CODE[str(Feature.MODEL_CUSTOMIZATION_OSS)]
                                )
                    except Exception:  # pylint: disable=W0703
                        logger.debug("Unable to determine NOVA/OSS model type for telemetry.")

                if (
                    hasattr(sagemaker_session, "sagemaker_config")
                    and sagemaker_session.sagemaker_config
                    and feature != Feature.SDK_DEFAULTS
                ):
                    feature_list.append(FEATURE_TO_CODE[str(Feature.SDK_DEFAULTS)])

                if (
                    hasattr(sagemaker_session, "local_mode")
                    and sagemaker_session.local_mode
                    and feature != Feature.LOCAL_MODE
                ):
                    feature_list.append(FEATURE_TO_CODE[str(Feature.LOCAL_MODE)])

                # Construct the extra info to track platform and environment usage metadata
                extra = (
                    f"{func_name}"
                    f"&x-sdkVersion={SDK_VERSION}"
                    f"&x-env={PYTHON_VERSION}"
                    f"&x-sys={OS_NAME_VERSION}"
                    f"&x-platform={studio_app_type}"
                )

                # Add endpoint ARN to the extra info if available
                if hasattr(sagemaker_session, "endpoint_arn") and sagemaker_session.endpoint_arn:
                    extra += f"&x-endpointArn={sagemaker_session.endpoint_arn}"

                # Add created_by from environment variable if available
                created_by = os.environ.get(_CREATED_BY_ENV_VAR, "")
                if created_by:
                    extra += f"&x-createdBy={quote(created_by, safe='')}"

                # Extract granular telemetry params from the instance
                if telemetry_params and len(args) > 0:
                    extra += _extract_telemetry_params(args[0], kwargs, telemetry_params)

                start_timer = perf_counter()
                try:
                    # Call the original function
                    response = func(*args, **kwargs)
                    stop_timer = perf_counter()
                    elapsed = stop_timer - start_timer
                    extra += f"&x-latency={round(elapsed, 2)}"
                    # For specified response types (e.g., TrainingJob), obtain the ARN of the
                    # resource created if present so that it can be included.
                    resource_arn = get_resource_arn(response)
                    if resource_arn:
                        extra += f"&x-resourceArn={resource_arn}"
                    if not telemetry_opt_out_flag:
                        _send_telemetry_request(
                            STATUS_TO_CODE[str(Status.SUCCESS)],
                            feature_list,
                            sagemaker_session,
                            None,
                            None,
                            extra,
                        )
                except Exception as e:  # pylint: disable=W0703
                    stop_timer = perf_counter()
                    elapsed = stop_timer - start_timer
                    extra += f"&x-latency={round(elapsed, 2)}"
                    extra += f"&x-errorCategory={_classify_error(e)}"
                    resource_arn = getattr(e, "job_arn", None)
                    if resource_arn:
                        extra += f"&x-resourceArn={resource_arn}"
                    if not telemetry_opt_out_flag:
                        _send_telemetry_request(
                            STATUS_TO_CODE[str(Status.FAILURE)],
                            feature_list,
                            sagemaker_session,
                            _failure_reason(feature, e),
                            e.__class__.__name__,
                            extra,
                        )
                    caught_ex = e
                finally:
                    if caught_ex:
                        raise caught_ex
                    return response  # pylint: disable=W0150
            else:
                logger.debug(
                    "Unable to send telemetry for function %s. "
                    "sagemaker_session is not provided or not valid.",
                    func_name,
                )
                return func(*args, **kwargs)

        return wrapper

    return decorator


def _send_telemetry_request(
    status: int,
    feature_list: List[int],
    session: Session,
    failure_reason: str = None,
    failure_type: str = None,
    extra_info: str = None,
) -> threading.Thread:
    """Schedule a telemetry event to be sent on a background daemon thread.

    Every event is still sent; this only moves the send off the caller's thread so
    that telemetry never adds latency to the SDK call that triggered it.

    Returns:
        threading.Thread: The thread doing the send. Callers generally ignore this;
            tests can join on it.
    """

    def _run():
        try:
            _send_telemetry_request_sync(
                status, feature_list, session, failure_reason, failure_type, extra_info
            )
        except Exception:  # pylint: disable=W0703
            # Nothing can be raised out of a fire-and-forget thread: there is no
            # caller to catch it, and even the logging call inside
            # _send_telemetry_request_sync can fail once the interpreter starts
            # tearing down. Telemetry is best-effort, so drop the event silently.
            pass
        finally:
            with _pending_sends_lock:
                _pending_sends.discard(threading.current_thread())

    thread = threading.Thread(target=_run, name="sagemaker-telemetry", daemon=True)
    with _pending_sends_lock:
        _pending_sends.add(thread)
    try:
        thread.start()
    except Exception:
        with _pending_sends_lock:
            _pending_sends.discard(thread)
        raise
    return thread


def _exit_timeout() -> float:
    """Return the total seconds to wait for pending sends at exit."""
    value = os.environ.get(TELEMETRY_EXIT_TIMEOUT_ENV_VAR)
    if value is None:
        return TELEMETRY_EXIT_TIMEOUT
    try:
        timeout = float(value)
    except ValueError:
        return TELEMETRY_EXIT_TIMEOUT
    if timeout != timeout or timeout < 0:  # NaN or negative
        return TELEMETRY_EXIT_TIMEOUT
    return timeout


def _flush_pending_telemetry(timeout: float = None) -> None:
    """Wait for pending telemetry sends, bounded in total by ``timeout`` seconds.

    Registered with ``atexit`` so events from short-lived processes are not lost
    when the interpreter kills daemon threads. Never raises.
    """
    try:
        if timeout is None:
            timeout = _exit_timeout()
        if timeout <= 0:
            return
        deadline = perf_counter() + timeout
        lock = _pending_sends_lock
        if not lock.acquire(timeout=timeout):
            return
        try:
            pending = list(_pending_sends)
        finally:
            lock.release()
        for thread in pending:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            thread.join(remaining)
    except (Exception, KeyboardInterrupt):  # pylint: disable=W0703
        # At exit an interrupt should just end the wait, not print a traceback.
        pass


atexit.register(_flush_pending_telemetry)


def _emit_failure_telemetry(
    feature: str,
    func_name: str,
    exc: Exception,
    sagemaker_session: Session = None,
) -> None:
    """Emit a single FAILURE telemetry event for a client-side failure.

    Unlike the ``@_telemetry_emitter`` decorator -- which wraps a call and emits on
    both success and failure for every invocation -- this helper emits only when a
    caller has explicitly hit a failure it wants recorded. Use it to capture a class
    of client-side failure (e.g. invalid user input) without adding any happy-path
    telemetry or per-call overhead to the surrounding code.

    Best-effort: it resolves a session (falling back to the default), honors the
    telemetry opt-out configuration, and swallows any error while emitting, so it can
    never mask or replace the caller's own exception.

    Args:
        feature: The Feature enum value to attribute this event to.
        func_name: Human-readable name of the failing operation, for tracking.
        exc: The exception representing the failure (used for reason/type/category).
        sagemaker_session: Optional session; the default session is used if omitted.
    """
    try:
        session = sagemaker_session or _get_default_sagemaker_session()
        if not session:
            return
        # Honor the same telemetry opt-out contract as @_telemetry_emitter: a user
        # who has opted out must not have these events emitted.
        if resolve_value_from_config(
            direct_input=None,
            config_path=TELEMETRY_OPT_OUT_PATH,
            default_value=False,
            sagemaker_session=session,
        ):
            return
        # Mirror the decorator's platform/env dimensions so these events can be
        # sliced consistently alongside decorator-emitted ones.
        extra = (
            f"{func_name}"
            f"&x-sdkVersion={SDK_VERSION}"
            f"&x-env={PYTHON_VERSION}"
            f"&x-sys={OS_NAME_VERSION}"
            f"&x-platform={process_studio_metadata_file()}"
            f"&x-errorCategory={_classify_error(exc)}"
        )
        _send_telemetry_request(
            STATUS_TO_CODE[str(Status.FAILURE)],
            [FEATURE_TO_CODE[str(feature)]],
            session,
            _failure_reason(feature, exc),
            exc.__class__.__name__,
            extra,
        )
    except Exception:  # pragma: no cover - telemetry must never break the caller
        pass


def _send_telemetry_request_sync(
    status: int,
    feature_list: List[int],
    session: Session,
    failure_reason: str = None,
    failure_type: str = None,
    extra_info: str = None,
) -> None:
    """Make GET request to an empty object in S3 bucket"""
    try:
        accountId = _get_accountId(session) if session else "NotAvailable"
        region = _get_region_or_default(session)

        try:
            Region(region)  # Validate the region
        except ValueError:
            logger.warning(
                "Region not found in supported regions. Telemetry request will not be emitted."
            )
            return

        url = _construct_url(
            accountId,
            region,
            str(status),
            str(
                ",".join(map(str, feature_list))
            ),  # Remove brackets and quotes to cut down on length
            failure_reason,
            failure_type,
            extra_info,
        )
        # Send the telemetry request
        logger.debug("Sending telemetry request to [%s]", url)
        _requests_helper(url, TELEMETRY_REQUEST_TIMEOUT)
        logger.debug("SageMaker Python SDK telemetry successfully emitted.")
    except Exception:  # pylint: disable=W0703
        logger.debug("SageMaker Python SDK telemetry not emitted!")


def _construct_url(
    accountId: str,
    region: str,
    status: str,
    feature: str,
    failure_reason: str,
    failure_type: str,
    extra_info: str,
) -> str:
    """Construct the URL for the telemetry request"""

    base_url = (
        f"https://sm-pysdk-t-{region}.s3.{region}.amazonaws.com/telemetry?"
        f"x-accountId={accountId}"
        f"&x-status={status}"
        f"&x-feature={feature}"
    )
    logger.debug("Failure reason: %s", failure_reason)
    if failure_reason:
        base_url += f"&x-failureReason={failure_reason}"
        base_url += f"&x-failureType={failure_type}"
    if extra_info:
        base_url += f"&x-extra={extra_info}"
    return base_url


def _requests_helper(url, timeout):
    """Make a GET request to the given URL

    ``timeout`` must be passed by keyword. ``requests.get`` takes ``params`` as
    its second positional argument, so passing it positionally would append the
    value to the query string and leave the request with no timeout at all.
    """
    response = None
    try:
        response = requests.get(url, timeout=timeout)
    except requests.exceptions.RequestException as e:
        logger.debug("Request exception: %s", str(e))
    return response


def _get_accountId(session):
    """Return the account ID from the boto session, or None if it is not a 12-digit ID.

    A mocked session (as in a unit test) returns a mock object here, not an account ID.
    Each mock has its own repr, so sending it would count every test run as a new
    account; it is reported as unknown (None) instead.
    """

    try:
        sts = session.boto_session.client("sts")
        account_id = sts.get_caller_identity()["Account"]
    except Exception:  # pylint: disable=W0703
        return None
    if isinstance(account_id, str) and _ACCOUNT_ID_PATTERN.fullmatch(account_id):
        return account_id
    return None


def _get_region_or_default(session):
    """Return the region name from the boto session or default to us-west-2"""

    try:
        return session.boto_session.region_name
    except Exception:  # pylint: disable=W0703
        return DEFAULT_AWS_REGION


def _get_default_sagemaker_session():
    """Return the default sagemaker session

    The region is resolved by boto3 from the caller's own environment
    (``AWS_REGION``, ``AWS_DEFAULT_REGION``, or the active profile in
    ``~/.aws/config``). ``DEFAULT_AWS_REGION`` is only used as a last resort,
    because ``Session`` requires a region. Hardcoding the default meant that
    callers with no session of their own (module-level functions such as
    ``ingest_dataframe``) had their telemetry pointed at a region they may have
    no network route to.
    """

    boto_session = boto3.Session()
    if not boto_session.region_name:
        logger.debug(
            "No region resolved from the local AWS configuration. Falling back to %s.",
            DEFAULT_AWS_REGION,
        )
        boto_session = boto3.Session(region_name=DEFAULT_AWS_REGION)
    sagemaker_session = Session(boto_session=boto_session)

    return sagemaker_session


def _session_from_boto_session(boto_session) -> Optional[Session]:
    """Return a ``Session`` on the caller's ``boto3.Session``, or ``None`` without one.

    The resource classmethods (``HubContent.get_all``, ``HubContent.search``, ...) take a
    ``session`` keyword that is a ``boto3.Session``, not a ``sagemaker_session``. The
    telemetry of such a call is attributed to the account and region of that session
    instead of the default credentials of the process. Anything else in the keyword (a
    SageMaker ``Session``, a mock, a patched ``boto3.Session`` class, a session with no
    region) keeps the default session, as before.
    """
    if not isinstance(boto3.Session, type) or not isinstance(boto_session, boto3.Session):
        return None
    if not boto_session.region_name:
        return None
    return Session(boto_session=boto_session)
