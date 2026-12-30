"""Periodic spend logging during a training loop."""

from __future__ import annotations

import logging
import threading
from typing import Callable

from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from .estimate import CostEstimate, PilotEstimate, MaxCost
from .usage import Projection, SessionMeter, UsageSnapshot, project

logger = logging.getLogger(__name__)
WARN_OVER_ESTIMATE = 0.25
TERMINAL = {"Stopped", "Failed", "Expired", "Deleting", "DeletionFailed"}


class SpendLogger:
    """Log tokens and spend on a background thread, whatever the training loop is doing.

    Reads the session's counters every ``interval_seconds``. Steps are optional: ``step()`` or
    ``optim_step(...)`` only count them, which adds the projection and the estimate comparison to the line.

        step 40 | 1.2M tokens, $12.40 at list price | projected 9.5M tokens, $95.00 for 300 steps | +58% vs estimate
    """

    def __init__(
        self,
        training_client,
        planned_steps: int | None = None,
        *,
        interval_seconds: float = 60,
        service_client=None,
        log: Callable[[str], None] | None = None,
        tokens_per_step: int | None = None,
        estimate: CostEstimate | MaxCost | PilotEstimate | None = None,
        start: bool = True,
        **meter_kwargs,
    ):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        self.meter = SessionMeter(service_client, training_client, **meter_kwargs)
        self.service_client = service_client
        self.training_client = training_client
        self.interval_seconds = interval_seconds
        self.planned_steps = planned_steps
        self.steps_done = 0
        self.log = log or logger.info
        self.last: UsageSnapshot | None = None
        # Billable tokens one step costs, for a fixed-shape loop (e.g. batch * seq_len train tokens). Lets the
        # projection divide by the step the lagging counters reflect instead of the live step count.
        self.tokens_per_step: int | None = tokens_per_step
        self.estimate = estimate
        self.warned = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    @property
    def running(self) -> bool:
        """True while the background thread is polling."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def _sagemaker_session(self):
        """The service client's SageMaker session, for telemetry."""
        client = self.service_client or getattr(self.training_client, "_service_client", None)
        return getattr(client, "_sagemaker_session", None)

    def start(self) -> None:
        """Start polling on a background thread; a no-op if already running."""
        if not self.running:
            self._start_polling()

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="SpendLogger.start")
    def _start_polling(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="budget.SpendLogger", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop polling and wait up to 5 seconds for the thread to exit."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def __enter__(self):
        """Return the logger; polling already started unless ``start=False``."""
        return self

    def __exit__(self, *exc):
        """Stop polling on exit."""
        self.stop()

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                usage = self.report()
            except Exception as e:  # informational: a failed read must not end the logger
                self.log(
                    f"could not read usage ({type(e).__name__}: {e}), retrying in {self.interval_seconds:g} s"
                )
            else:
                if usage.status in TERMINAL:
                    self.log(f"session is {usage.status}, stopped polling")
                    return
            self._stop.wait(self.interval_seconds)

    def optim_step(self, *args, **kwargs):
        """Composition wrapper: submit the optim_step and count the step. Returns the SDK future."""
        fut = self.training_client.optim_step(*args, **kwargs)
        self.step()
        return fut

    def step(self) -> None:
        """Count one training step."""
        with self._lock:
            self.steps_done += 1

    def usage(self) -> UsageSnapshot:
        """Read current usage and keep it as ``last``."""
        self.last = self.meter.read(step=self.steps_done)
        return self.last

    def projection(self, planned_steps: int | None = None) -> Projection | None:
        """Project the last reading to ``planned_steps``; None until a step is counted."""
        planned = planned_steps or self.planned_steps
        if not planned or not self.steps_done or self.last is None:
            return None
        return project(
            self.last,
            self.steps_done,
            max(planned, self.steps_done),
            type(self).__name__,
            tokens_per_step=self.tokens_per_step,
        )

    def format_line(self, usage: UsageSnapshot, projection: Projection | None) -> str:
        """Format one log line for a reading and its projection."""
        line = f"{_tok(usage.total_tokens)} tokens, ${usage.total_usd:.2f} at list price"
        if self.steps_done:
            line = f"step {self.steps_done} | {line}"
        if projection is not None:
            line += (
                f" | projected {_tok(sum(projection.projected_tokens.values()))} tokens, "
                f"${projection.projected_total_usd:.2f} for {projection.planned_steps} steps"
            )
            delta = self._vs_estimate(projection)
            if delta is not None:
                line += f" | {delta:+.0%} vs {self._estimate_word()}"
        return line

    def _estimate_word(self) -> str:
        return "max" if isinstance(self.estimate, MaxCost) else "estimate"

    def _vs_estimate(self, projection: Projection) -> float | None:
        if self.estimate is None:
            return None
        if isinstance(self.estimate, MaxCost):
            est = self.estimate.tokens["total"]
            got = sum(projection.projected_tokens.values())
        elif isinstance(self.estimate, PilotEstimate):
            est, got = self.estimate.expected.usd["total"], projection.projected_total_usd
        else:
            est, got = self.estimate.usd["total"], projection.projected_total_usd
        return got / est - 1 if est else None

    def report(self) -> UsageSnapshot:
        """Read usage, log one line, and warn once if the projection is over the estimate."""
        usage = self.usage()
        projection = self.projection()
        self.log(self.format_line(usage, projection))
        delta = self._vs_estimate(projection) if projection is not None else None
        if delta is not None and delta > WARN_OVER_ESTIMATE and not self.warned:
            self.warned = True
            if isinstance(self.estimate, MaxCost):
                what = (
                    f"{_tok(sum(projection.projected_tokens.values()))} tokens",
                    f"{_tok(self.estimate.tokens['total'])} tokens",
                )
            elif isinstance(self.estimate, PilotEstimate):
                what = (
                    f"${projection.projected_total_usd:.2f}",
                    f"${self.estimate.expected.usd['total']:.2f}",
                )
            else:
                what = (
                    f"${projection.projected_total_usd:.2f}",
                    f"${self.estimate.usd['total']:.2f}",
                )
            self.log(
                f"warning: projected {what[0]} is {delta:.0%} above the {self._estimate_word()} of {what[1]}"
            )
        return usage


def _tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)
