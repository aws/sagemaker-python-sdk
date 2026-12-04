"""Read BillableTokenUsage from DescribeTrainingSession, price it, project it (mode C)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable

from .exceptions import PricingUnavailableError
from .pricing import DIMS, USAGE_KEY, Prices, get_prices

logger = logging.getLogger(__name__)

AGGREGATION_LAG_NOTE = (
    "BillableTokenUsage is aggregated by the service about once a minute, so the usage read "
    "reflects operations completed up to roughly a minute before the Describe call, not "
    "necessarily the last step submitted."
)


TOKEN_CAP_HINT = "To cap on billed tokens instead, pass max_billed_tokens=N."
SERVICE_STEP_SOURCE = "DescribeJob ProgressInfo.CurrentStep"

JOB_USAGE_KEY = {**USAGE_KEY, "train": "TrainTokenCount"}
# Job category -> pricing kind (see pricing.SKU). Only AgentRFT jobs have a budget monitor.
_JOB_BILLING = {"AgentRFT": "mtrl_job"}


def _detail(describe_response: dict) -> dict:
    """Normalize a DescribeTrainingSession or DescribeJob response to the session detail shape."""
    if "JobConfigDocument" in describe_response or "JobStatus" in describe_response:
        doc = describe_response.get("JobConfigDocument") or "{}"
        out = (json.loads(doc) if isinstance(doc, str) else doc).get("ServiceOutput") or {}
        raw = out.get("BillableTokenUsage") or {}
        return {
            "TrainingSessionName": describe_response.get("JobName", ""),
            "TrainingSessionStatus": describe_response.get("JobStatus", ""),
            "BillableTokenUsage": {
                USAGE_KEY[k]: raw.get(JOB_USAGE_KEY[k], raw.get(USAGE_KEY[k], 0)) for k in DIMS
            },
            "LastModifiedTime": describe_response.get("LastModifiedTime"),
            "ProgressInfo": out.get("ProgressInfo") or {},
        }
    return describe_response.get("TrainingSessionDetail", describe_response) or {}


@dataclass(frozen=True)
class UsageSnapshot:
    """One priced reading of a session's BillableTokenUsage."""

    session_name: str
    status: str
    tokens: dict
    usd: dict
    total_tokens: int
    total_usd: float
    last_modified: str
    observed_at: str
    sequence_number: int | None = None
    step: int | None = None

    def describe_step(self) -> str:
        """Say which step or operation this reading reflects."""
        if self.step is not None:
            return f"usage read after step {self.step}"
        if self.sequence_number is not None:
            return f"usage read after operation #{self.sequence_number}"
        return "usage read at an unknown step"


def read_usage(
    describe_response: dict,
    prices: Prices,
    *,
    sequence_number: int | None = None,
    step: int | None = None,
    now: Callable[[], datetime] | None = None,
) -> UsageSnapshot:
    """Build a ``UsageSnapshot`` from a DescribeTrainingSession or DescribeJob response, priced at ``prices``."""
    d = _detail(describe_response)
    raw = d.get("BillableTokenUsage", {}) or {}
    tokens = {k: int(raw.get(USAGE_KEY[k], 0) or 0) for k in DIMS}
    usd = {k: tokens[k] * prices.per_token(k) for k in DIMS}
    ts = (now or (lambda: datetime.now(timezone.utc)))().isoformat(timespec="seconds")
    lm = d.get("LastModifiedTime")
    return UsageSnapshot(
        session_name=d.get("TrainingSessionName", ""),
        status=d.get("TrainingSessionStatus", ""),
        tokens=tokens,
        usd=usd,
        total_tokens=sum(tokens.values()),
        total_usd=sum(usd.values()),
        last_modified=lm.isoformat() if hasattr(lm, "isoformat") else str(lm or ""),
        observed_at=ts,
        sequence_number=sequence_number,
        step=step,
    )


@dataclass(frozen=True)
class Projection:
    """Spend so far and the projection to ``planned_steps``, in tokens and in USD at list price."""

    usage: UsageSnapshot
    steps_done: int
    planned_steps: int
    projected_tokens: dict
    projected_usd: dict
    projected_total_usd: float
    steps_source: str
    note: str = AGGREGATION_LAG_NOTE
    prices: Prices | None = None
    base_model: str = ""
    region: str = ""

    def summary(self) -> str:
        """One-line summary of spend so far and the projected total."""
        return (
            f"spent ${self.usage.total_usd:.4f} after {self.steps_done} steps ({self.usage.describe_step()}); "
            f"projected ${self.projected_total_usd:.2f} for {self.planned_steps} steps"
        )


class SessionMeter:
    """Resolves how to Describe a session or job and how to price it; shared by SpendLogger, BudgetGuard, project_cost.

    Describe goes through ``describe_fn`` if given, else ``sagemaker_client.describe_training_session`` (or
    ``describe_job`` when ``job_category`` is set), else the ServiceClient's own boto3 client
    (``service_client._sagemaker_client``: private today).
    Prices come from ``prices`` / ``price_per_1m`` or the Price List for ``base_model`` (default: the
    TrainingClient's resolved base model ARN, ``training_client._base_model``, also private today).
    """

    def __init__(
        self,
        service_client=None,
        training_client=None,
        *,
        session_name: str | None = None,
        describe_fn: Callable[[str], dict] | None = None,
        sagemaker_client=None,
        prices: Prices | None = None,
        price_per_1m: dict | None = None,
        base_model: str | None = None,
        region: str | None = None,
        pricing_client=None,
        job_category: str | None = None,
    ):
        self.training_client = training_client
        self.session_name = session_name or getattr(training_client, "training_session_name", None)
        self.job_category = job_category
        if not self.session_name:
            raise ValueError("need a training_client or session_name")
        client = sagemaker_client or getattr(service_client, "_sagemaker_client", None)
        if describe_fn is not None:
            self._describe = describe_fn
        elif client is not None and job_category is not None:
            self._describe = lambda name: client.describe_job(
                JobName=name, JobCategory=job_category
            )
        elif client is not None:
            self._describe = lambda name: client.describe_training_session(TrainingSessionName=name)
        else:
            raise ValueError(
                "need a service_client, sagemaker_client or describe_fn to Describe the session"
            )
        self.region = region or getattr(service_client, "_region", None) or "us-west-2"
        self.base_model = base_model or getattr(training_client, "_base_model", None) or ""
        if prices is None:
            if price_per_1m is None and not self.base_model:
                raise ValueError("need base_model (or prices / price_per_1m) to price the session")
            try:
                prices = get_prices(
                    self.base_model or "unpriced",
                    region=self.region,
                    price_per_1m=price_per_1m,
                    pricing_client=pricing_client,
                    kind=_JOB_BILLING.get(job_category) if job_category else "session",
                )
            except PricingUnavailableError as e:  # a monitor can still cap on tokens
                raise PricingUnavailableError(e.reason, hint=f"{e.hint} {TOKEN_CAP_HINT}") from e
        self.prices = prices

    def describe(self) -> dict:
        """Describe this session or job."""
        return self._describe(self.session_name)

    def sequence_number(self) -> int | None:
        """The training client's current operation sequence number, or None."""
        tc = self.training_client
        if tc is None:
            return None
        seq = getattr(tc, "current_sequence_number", None)
        return int(seq) if seq is not None else None

    def read(self, step: int | None = None) -> UsageSnapshot:
        """Read the billed tokens and their list-price cost."""
        return read_usage(
            self.describe(), self.prices, sequence_number=self.sequence_number(), step=step
        )

    def read_with_progress(self, step: int | None = None) -> tuple[UsageSnapshot, int | None]:
        """Usage plus the step the service reports (DescribeJob ProgressInfo.CurrentStep; None for a session)."""
        d = self.describe()
        current = (_detail(d).get("ProgressInfo") or {}).get("CurrentStep")
        current = int(current) if current is not None else None
        return (
            read_usage(
                d, self.prices, sequence_number=self.sequence_number(), step=step or current
            ),
            current,
        )


def reflected_steps(usage: UsageSnapshot, steps_done: int, tokens_per_step: int | None) -> int:
    """How many steps the usage counters actually cover.

    BillableTokenUsage lags the loop by up to one aggregation window, so dividing a stale total by the live step
    count under-projects (and the projection oscillates as the sweep catches up). When the loop has a fixed token
    cost per step, ``total_tokens // tokens_per_step`` is the step the counters reflect; it never exceeds
    ``steps_done`` and is at least 1 once anything has been billed.

    ``tokens_per_step`` must come from the loop shape (e.g. ``batch * seq_len`` train tokens). It cannot be learned
    from the counters: an advance between two reads covers however many steps the sweep folded in, and a value
    that is k times too large makes the projection k times too high.
    """
    if not tokens_per_step or tokens_per_step <= 0 or usage.total_tokens <= 0:
        return steps_done
    return max(1, min(steps_done, usage.total_tokens // tokens_per_step))


def proven_steps(usage: UsageSnapshot, responses_per_step: int, max_tokens: int) -> int:
    """The fewest steps the billed sample tokens can come from, with no response above ``max_tokens``.

    The usage sweep can fold in sampling for a step the caller has not counted yet; this count is a floor on the
    steps the usage reflects.
    """
    cap = responses_per_step * max_tokens
    if cap <= 0:
        return 0
    return -(-usage.tokens["sample"] // cap)


def project(
    usage: UsageSnapshot,
    steps_done: int,
    planned_steps: int,
    steps_source: str = "caller",
    tokens_per_step: int | None = None,
) -> Projection:
    """Scale usage after ``steps_done`` steps linearly to ``planned_steps`` steps."""
    if steps_done < 1:
        raise ValueError("steps_done must be >= 1 to project")
    if planned_steps < steps_done:
        raise ValueError("planned_steps must be >= steps_done")
    basis = reflected_steps(usage, steps_done, tokens_per_step)
    if basis != steps_done:
        steps_source = f"{steps_source}; usage reflects {basis} of {steps_done} steps"
    scale = planned_steps / basis
    ptok = {d: int(round(usage.tokens[d] * scale)) for d in DIMS}
    pusd = {d: usage.usd[d] * scale for d in DIMS}
    return Projection(
        usage=usage,
        steps_done=steps_done,
        planned_steps=planned_steps,
        projected_tokens=ptok,
        projected_usd=pusd,
        projected_total_usd=sum(pusd.values()),
        steps_source=steps_source,
    )


def project_cost(
    target: Any,
    planned_steps: int,
    steps_done: int | None = None,
    *,
    service_client=None,
    ops_per_step: int = 2,
    tokens_per_step: int | None = None,
    **meter_kwargs,
) -> Projection:
    """Mode C: scale the spend so far to ``planned_steps``.

    ``target`` is a TrainingClient, a SpendLogger/BudgetGuard (which count optim steps), or a session or job name.
    ``steps_done`` is required for a session name; a job name (``job_category`` set) takes it from DescribeJob's
    ``ProgressInfo.CurrentStep`` when omitted. For a bare TrainingClient it is approximated from the public
    ``current_sequence_number`` (every submitted op: forward_backward, optim_step, save_*) divided by
    ``ops_per_step`` (default 2 = one forward_backward + one optim_step per step); pass ``steps_done`` when the
    loop shape differs. The SDK has no optim-step counter.

    ``tokens_per_step`` (billable tokens one step costs, for a fixed-shape loop) lets the projection divide by the
    step the lagging counters reflect instead of the live step; a SpendLogger/BudgetGuard target supplies its own.
    """
    steps_source = "caller"
    meter_target = target
    if hasattr(target, "steps_done") and hasattr(target, "meter"):
        meter = target.meter
        if steps_done is None:
            steps_done, steps_source = target.steps_done, type(target).__name__
        if tokens_per_step is None:
            tokens_per_step = getattr(target, "tokens_per_step", None)
    elif isinstance(target, str):
        meter = SessionMeter(service_client, session_name=target, **meter_kwargs)
    else:
        meter = SessionMeter(service_client, meter_target, **meter_kwargs)
        if steps_done is None:
            seq = meter.sequence_number()
            if not seq:
                raise ValueError(
                    "steps_done is required: the TrainingClient has submitted no operations yet"
                )
            steps_done, steps_source = (
                max(1, seq // max(1, ops_per_step)),
                f"current_sequence_number//{ops_per_step}",
            )
    usage, current = meter.read_with_progress(step=steps_done)
    if steps_done is None and current:
        steps_done, steps_source = current, SERVICE_STEP_SOURCE
    if steps_done is None:
        raise ValueError("steps_done is required when target is a session name")
    if steps_done < 1:
        raise ValueError(
            "no training step has finished yet; estimate after the first step completes"
        )
    p = project(usage, steps_done, planned_steps, steps_source, tokens_per_step=tokens_per_step)
    return replace(p, prices=meter.prices, base_model=meter.base_model, region=meter.region)
