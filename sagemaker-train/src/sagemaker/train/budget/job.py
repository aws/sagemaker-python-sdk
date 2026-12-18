"""Wait for an AgentRFT job and stop it once its spend reaches a budget."""

from __future__ import annotations

import json
import logging
import time
from typing import Callable

from sagemaker.core.utils.exceptions import TimeoutExceededError

from .exceptions import BudgetExceededError, PricingUnavailableError
from .guard import NO_CAP
from .pricing import Prices, get_prices
from .usage import TOKEN_CAP_HINT, UsageSnapshot, read_usage

logger = logging.getLogger(__name__)

TERMINAL = ("Completed", "Failed", "Stopped")
_ZERO = Prices(prefill=0.0, sample=0.0, train=0.0)


def _config(job) -> dict:
    doc = job.job_config_document
    return (json.loads(doc) if isinstance(doc, str) else doc) or {}


def _snapshot(job, prices: Prices) -> UsageSnapshot:
    return read_usage(
        {
            "JobName": job.job_name,
            "JobStatus": job.job_status,
            "JobConfigDocument": job.job_config_document,
            "LastModifiedTime": job.last_modified_time,
        },
        prices,
        step=(_config(job).get("ServiceOutput", {}).get("ProgressInfo") or {}).get("CurrentStep"),
    )


def _output_model_package(job) -> str | None:
    """The job's own checkpoint: on stop, RFT copies its latest resumable checkpoint here before Stopped."""
    if job.job_status not in TERMINAL:
        return None
    return _config(job).get("ServiceOutput", {}).get("OutputModelPackageArn")


def _spent(usage, priced: bool) -> str:
    """'$S (T tokens, ' when the job is priced, else 'T tokens (' : the caller appends 'P% ...)'."""
    if priced:
        return f"${usage.total_usd:.4f} ({usage.total_tokens:,} tokens, "
    return f"{usage.total_tokens:,} tokens ("


def wait_with_budget(
    job,
    max_budget_usd: float | None = None,
    max_billed_tokens: int | None = None,
    *,
    poll: int = 60,
    timeout: int | None = None,
    stop_timeout: int = 600,
    warn_at_percent: tuple = (80,),
    prices: Prices | None = None,
    price_per_1m: dict | None = None,
    pricing_client=None,
    log: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> UsageSnapshot:
    """Poll the job, warn at each ``warn_at_percent``, and call ``StopJob`` once spend reaches the cap.

    Returns the last usage when the job ends on its own. On a breach, waits for the job to stop and raises
    ``BudgetExceededError`` with the job's output model package, the checkpoint to resume from. If the job
    is still not stopped ``stop_timeout`` seconds after ``StopJob``, the error is raised anyway, says so, and
    carries no checkpoint.
    ``TimeoutExceededError`` leaves the job running.
    """
    if max_budget_usd is None and max_billed_tokens is None:
        raise ValueError(NO_CAP)
    if max_budget_usd is not None and max_budget_usd <= 0:
        raise ValueError("max_budget_usd must be > 0")
    log = log or logger.warning
    region = job.job_arn.split(":")[3]
    if prices is None:
        if max_budget_usd is None and price_per_1m is None:
            prices = _ZERO
        else:
            try:
                prices = get_prices(
                    _config(job).get("TrainingConfig", {}).get("BaseModelArn", ""),
                    region=region,
                    price_per_1m=price_per_1m,
                    pricing_client=pricing_client,
                    kind="mtrl_job",
                )
            except PricingUnavailableError as e:  # a monitor can still cap on tokens
                raise PricingUnavailableError(e.reason, hint=f"{e.hint} {TOKEN_CAP_HINT}") from e
    priced = prices is not _ZERO  # a token budget with no price loaded: report tokens, not $0
    limit = " / ".join(
        ([f"${max_budget_usd:.2f}"] if max_budget_usd is not None else [])
        + ([f"{max_billed_tokens:,} tokens"] if max_billed_tokens is not None else [])
    )
    warned: set = set()
    start = now()
    while True:
        job.refresh()
        usage = _snapshot(job, prices)
        pct = max(
            100 * usage.total_usd / max_budget_usd if max_budget_usd else 0.0,
            100 * usage.total_tokens / max_billed_tokens if max_billed_tokens else 0.0,
        )
        for w in sorted(warn_at_percent):
            if w < 100 and pct >= w and w not in warned:
                warned.add(w)
                log(
                    f"budget {w:g}% reached: job {job.job_name} spent {_spent(usage, priced)}"
                    f"{pct:.0f}% of {limit}) | {usage.describe_step()}"
                )
        if pct >= 100 and job.job_status not in TERMINAL:
            break
        if job.job_status in TERMINAL:
            return usage
        if timeout is not None and now() - start >= timeout:
            raise TimeoutExceededError(resource_type="Job", status=job.job_status)
        sleep(poll)
    reason = (
        f"BudgetExceeded: job {job.job_name} spent {_spent(usage, priced)}{pct:.0f}%) >= {limit} | "
        f"{usage.describe_step()}"
    )
    log(f"{reason}; stopping the job")
    job.stop()
    stop_requested = now()
    while job.job_status not in TERMINAL:
        if now() - stop_requested >= stop_timeout:
            reason += f"; stop requested, job still {job.job_status} after {stop_timeout} s"
            break
        sleep(poll)
        job.refresh()
    else:
        reason += "; job stopped"
    raise BudgetExceededError(reason, _output_model_package(job), usage.total_usd, usage)
