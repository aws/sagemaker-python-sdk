"""Decorators for RFT integration.

Provides sagemaker_rft_handler decorator for AgentCore Runtime entrypoints.
"""

from __future__ import absolute_import, annotations

import asyncio
import logging
import math
from functools import wraps
from typing import Any, Callable, Optional

from sagemaker.train.rft.context import set_rollout_context, clear_rollout_context
from sagemaker.train.rft.feedback import (
    _VALID_STOP_REASONS,
    RolloutFeedbackClient,
    _exception_origin,
    _is_already_processed_error,
    _is_trajectory_already_processed,
)

logger = logging.getLogger(__name__)


def sagemaker_rft_handler(
    func: Optional[Callable] = None, *, send_error_message: bool = True
) -> Callable:
    """Wrap an AgentCore Runtime entrypoint to handle the RFT rollout lifecycle.

    Automatically:
    1. Sets rollout context (metadata + inference_params) for header injection
    2. On success, calls CompleteTrajectory + UpdateReward for valid rewards,
       passing the result's optional ``stop_reason`` and ``diagnostics``
    3. On error, calls report_error (with the result's ``stop_reason``, default
       "error", when the handler returns ``{"status": "error", ...}``)
    4. Clears context when done

    Works with both sync and async functions accepting a ``payload`` dict.
    Any additional positional and keyword arguments are forwarded unchanged
    to the handler.

    For an async function the
    blocking feedback calls run in a worker thread (``asyncio.to_thread``), so
    they never block the event loop.

    Use it bare (``@sagemaker_rft_handler``) or with options
    (``@sagemaker_rft_handler(send_error_message=False)``).

    Error text is sent off the host: when the handler raises, ``str(exception)``
    is sent to the RFT Runtime Service as the rollout's ``ErrorMessage``, with
    ``StopReason="error"``; when it returns ``{"status": "error", "error": ...}``,
    that ``error`` value is sent the same way. The service models the field as
    sensitive and stores it in S3 encrypted under the job's KMS key; this module
    logs only the error type and length. The text is truncated to 16384 UTF-16
    code units.

    Args:
        func: The entrypoint to wrap. Omit it to pass options.
        send_error_message: Whether to send the error text as ``ErrorMessage``
            (default True). Pass False to keep it on the host: failed rollouts
            are still reported with ``StopReason="error"``, but without
            ``ErrorMessage``.

    Raises:
        TypeError: If ``send_error_message`` is not a bool, or ``func`` is given
            and is not callable.

    Example::

        from sagemaker.train.rft import sagemaker_rft_handler
        from sagemaker.train.rft.adapters.strands import wrap_model
        from strands import Agent
        from strands.models.openai import OpenAIModel

        model = wrap_model(OpenAIModel(client_args={...}, model_id="my-model"))
        agent = Agent(model=model, tools=[...])

        @app.entrypoint
        @sagemaker_rft_handler(send_error_message=False)
        async def invoke_agent(payload):
            result = await agent.invoke_async(payload["instance"]["prompt"])
            return {"reward": compute_reward(result)}
    """
    if not isinstance(send_error_message, bool):
        raise TypeError(
            f"send_error_message must be a bool, got {type(send_error_message).__name__}."
        )
    if func is None:
        return lambda f: _wrap_handler(f, send_error_message)
    return _wrap_handler(func, send_error_message)


def _wrap_handler(func: Callable, send_error_message: bool) -> Callable:
    """Return ``func`` wrapped with the rollout lifecycle; see sagemaker_rft_handler."""
    if not callable(func):
        raise TypeError(
            f"sagemaker_rft_handler expects a callable, got {type(func).__name__}; "
            "pass options as keywords, e.g. sagemaker_rft_handler(send_error_message=False)."
        )
    if asyncio.iscoroutinefunction(func):

        @wraps(func)
        async def async_wrapper(payload: dict, *args, **kwargs) -> Any:
            feedback = _start_rollout(payload)
            try:
                result = await func(payload, *args, **kwargs)
            except Exception as e:
                error_str = str(e)
                if _skip_already_processed(e, error_str):
                    return {"status": "skipped", "error": error_str}
                _log_rollout_failure(e, error_str)
                await asyncio.to_thread(_report_error, feedback, error_str, send_error_message)
                raise
            else:
                await asyncio.to_thread(_report_result, feedback, result, send_error_message)
                return result
            finally:
                clear_rollout_context()

        return async_wrapper

    @wraps(func)
    def sync_wrapper(payload: dict, *args, **kwargs) -> Any:
        feedback = _start_rollout(payload)
        try:
            result = func(payload, *args, **kwargs)
        except Exception as e:
            error_str = str(e)
            if _skip_already_processed(e, error_str):
                return {"status": "skipped", "error": error_str}
            _log_rollout_failure(e, error_str)
            _report_error(feedback, error_str, send_error_message)
            raise
        else:
            _report_result(feedback, result, send_error_message)
            return result
        finally:
            clear_rollout_context()

    return sync_wrapper


def _start_rollout(payload: dict) -> RolloutFeedbackClient:
    """Set the rollout context from ``payload`` and return its feedback client."""
    metadata = payload.get("metadata") or {}
    inference_params = payload.get("inferenceParams") or payload.get("inference_params")
    # Build the client first: it validates the metadata, and a rejected value must
    # not leave the rollout context set.
    feedback = RolloutFeedbackClient(metadata)
    set_rollout_context(metadata, inference_params)
    return feedback


def _skip_already_processed(error: Exception, error_str: str) -> bool:
    """Return True, with a warning naming only type and length, if the trajectory is final.

    Recognizes the typed service rejection raised by RolloutFeedbackClient and,
    for other errors such as an inference client error, the service's marker
    text in the error string.
    """
    if not (_is_already_processed_error(error) or _is_trajectory_already_processed(error_str)):
        return False
    logger.warning(
        "Trajectory already processed, skipping: error_type=%s error_length=%d",
        type(error).__name__,
        len(error_str),
    )
    return True


def _log_rollout_failure(error: Exception, error_str: str) -> None:
    """Log a failed rollout by error type and length only."""
    logger.error(
        "RFT rollout failed: error_type=%s error_length=%d",
        type(error).__name__,
        len(error_str),
    )


def _report_error(
    feedback: RolloutFeedbackClient, error_str: str, send_error_message: bool
) -> None:
    """Report a handler error; a failure to report is logged by type and location only."""
    try:
        feedback.report_error(error_str, send_error_message=send_error_message)
    except Exception as e:  # pylint: disable=broad-except
        logger.error(
            "Failed to report rollout error: error_type=%s at %s",
            type(e).__name__,
            _exception_origin(e),
        )


def _report_result(feedback: RolloutFeedbackClient, result: Any, send_error_message: bool) -> None:
    """Report a handler result; a failure is non-fatal and logged by type and location only."""
    try:
        _handle_result(feedback, result, send_error_message)
    except Exception as e:  # pylint: disable=broad-except
        logger.error(
            "Failed to report rollout result (non-fatal): error_type=%s at %s",
            type(e).__name__,
            _exception_origin(e),
        )


def _text_length(value: Any) -> int:
    """Return the length of ``value`` as text, or -1 if it cannot be converted."""
    try:
        return len(value if isinstance(value, str) else str(value))
    except Exception:  # pylint: disable=broad-except
        return -1


def _error_stop_reason(stop_reason: Any) -> str:
    """Return an error result's ``stop_reason`` if it is allowed, else "error"."""
    if isinstance(stop_reason, str) and stop_reason in _VALID_STOP_REASONS:
        return stop_reason
    return "error"


def _handle_result(
    feedback: RolloutFeedbackClient, result: Any, send_error_message: bool = True
) -> None:
    """Handle rollout result: report success or error based on result status."""
    if not isinstance(result, dict):
        return

    # If the agent reported an error, mark trajectory as failed.
    # This catches cases where the agent returns {"status": "error", "reward": 0.0}
    # instead of raising — e.g. streaming errors caught by the agent.
    status = result.get("status", "")
    if status == "skipped":
        logger.info("Trajectory already processed, skipping feedback reporting")
        return
    if status == "error":
        error_msg = result.get("error", "unknown error")
        # The error text may hold sensitive data: log only its type and length.
        logger.warning(
            "Agent returned error status: error_type=%s error_length=%d",
            type(error_msg).__name__,
            _text_length(error_msg),
        )
        feedback.report_error(
            error_msg,
            stop_reason=_error_stop_reason(result.get("stop_reason")),
            send_error_message=send_error_message,
        )
        return

    reward = result.get("reward")
    try:
        rewards = [reward] if isinstance(reward, (int, float)) else list(reward)
    except TypeError:
        rewards = []

    if not rewards or not all(
        isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
        for value in rewards
    ):
        feedback.report_error(
            "Handler result must contain a finite numeric reward "
            "or a non-empty iterable of finite numeric rewards",
            send_error_message=send_error_message,
        )
        return

    # Optional fields: report_complete drops an invalid value with a warning, never raises.
    feedback.report_complete(
        rewards, stop_reason=result.get("stop_reason"), diagnostics=result.get("diagnostics")
    )
