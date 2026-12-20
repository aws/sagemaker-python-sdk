"""Client-side budget guard: warn at 80%/100% of a budget and save+stop the session at 100%.

Checks after each optim_step and, on a background thread, once a minute whatever the loop is doing. It does
not protect against a crashed or killed script (the thread dies with the process).
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Callable

from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter
from .exceptions import BudgetExceededError
from .logger import TERMINAL
from .usage import SessionMeter, UsageSnapshot

logger = logging.getLogger(__name__)

DETAIL_TYPE = "SageMaker TrainingSession Budget"
ON_BREACH = ("save_and_stop", "stop", "raise", "warn")
NO_CAP = (
    "Set a budget to stop at: pass max_budget_usd (USD at list price), max_billed_tokens, or both."
)


class BudgetGuard:
    """Warn at each ``warn_at_percent`` and act on ``on_breach`` at 100% of a session budget.

    The budget is ``max_budget_usd`` (USD at list price), ``max_billed_tokens``, or both. The guard checks
    after each ``optim_step`` and, unless ``start=False``, on a background thread every ``interval_seconds``.
    """

    def __init__(
        self,
        service_client,
        training_client,
        max_budget_usd: float | None = None,
        warn_at_percent: tuple = (80, 100),
        on_breach: str = "save_and_stop",
        eventbridge_bus: str | None = None,
        *,
        max_billed_tokens: int | None = None,
        events_client=None,
        event_source: str = "sagemaker.train.budget",
        save_timeout: float = 600,
        log: Callable[[str], None] | None = None,
        interval_seconds: float = 60,
        start: bool = True,
        **meter_kwargs,
    ):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        if max_budget_usd is None and max_billed_tokens is None:
            raise ValueError(NO_CAP)
        if max_budget_usd is not None and max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be > 0")
        if on_breach not in ON_BREACH:
            raise ValueError(f"on_breach must be one of {ON_BREACH}")
        self._priced = bool(meter_kwargs.get("prices") or meter_kwargs.get("price_per_1m"))
        if max_budget_usd is None:
            meter_kwargs.setdefault("price_per_1m", {"prefill": 0.0, "sample": 0.0, "train": 0.0})
        self.meter = SessionMeter(service_client, training_client, **meter_kwargs)
        self.service_client = service_client
        self.training_client = training_client
        self.max_budget_usd = max_budget_usd
        self.max_billed_tokens = max_billed_tokens
        self.warn_at_percent = tuple(sorted(float(w) for w in warn_at_percent))
        self.on_breach = on_breach
        self.eventbridge_bus = eventbridge_bus
        self._events = events_client
        self.event_source = event_source
        self.save_timeout = save_timeout
        self.log = log or logger.warning
        self.steps_done = 0
        self.warned: set = set()
        self.last: UsageSnapshot | None = None
        self.breached = False
        self.exception: BudgetExceededError | None = None
        self.interval_seconds = interval_seconds
        # Guards the counters and flags only. Describe, the warnings and the save-and-stop run outside it,
        # so neither thread waits on the other's network calls.
        self._lock = threading.RLock()
        self._events_lock = threading.Lock()
        self._breach_done = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    # ── loop hooks ───────────────────────────────────────────────────────────

    @property
    def running(self) -> bool:
        """True while the background thread is polling."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def _sagemaker_session(self):
        """The service client's SageMaker session, for telemetry."""
        return getattr(self.service_client, "_sagemaker_session", None)

    def start(self) -> None:
        """Start polling on a background thread; a no-op if already running."""
        if not self.running:
            self._start_polling()

    @_telemetry_emitter(feature=Feature.MODEL_CUSTOMIZATION, func_name="BudgetGuard.start")
    def _start_polling(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="budget.BudgetGuard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop polling and wait up to 5 seconds for the thread to exit."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def __enter__(self):
        """Return the guard; polling already started unless ``start=False``."""
        return self

    def __exit__(self, *exc):
        """Stop polling on exit."""
        self.stop()

    def optim_step(self, *args, **kwargs):
        """Composition wrapper: submit optim_step, then check the budget. Raises BudgetExceededError on breach."""
        with self._lock:
            if self.exception is not None:
                raise self.exception
        fut = self.training_client.optim_step(*args, **kwargs)
        self.check()
        return fut

    def step(self) -> UsageSnapshot:
        """Same as ``check()``."""
        return self.check()

    def check(self) -> UsageSnapshot:
        """Call after each optim_step. Warns at each ``warn_at_percent`` value once; handles the breach at 100%."""
        with self._lock:
            if self.exception is not None:
                raise self.exception
            self.steps_done += 1
            step = self.steps_done
        return self._evaluate(self.meter.read(step=step))

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            with self._lock:
                if self.breached:
                    return
                step = self.steps_done
            try:
                usage = self.meter.read(step=step)
            except Exception as e:  # the next tick retries; the loop-side check still raises
                self.log(
                    f"budget check could not read usage ({type(e).__name__}: {e}), "
                    f"retrying in {self.interval_seconds:g} s"
                )
                continue
            try:
                self._evaluate(usage)
            except BudgetExceededError as e:
                self.log(f"budget breach handled in the background: {e.stop_reason}")
                return
            if self.breached or usage.status in TERMINAL:
                return

    def _evaluate(self, usage: UsageSnapshot) -> UsageSnapshot:
        """Record ``usage``, warn and handle the breach. Raises BudgetExceededError once the session is stopped."""
        with self._lock:
            self.last = usage
            pct = self.percent_used(usage)
            new_warnings = [w for w in self.warn_at_percent if pct >= w and w not in self.warned]
            self.warned.update(new_warnings)
            mine = pct >= 100 and not self.breached
            if mine:
                self.breached = True
            other_breaching = self.breached and not mine
        for w in new_warnings:
            self._warn(w, pct, usage)
        if mine:
            try:
                self._breach(pct, usage)
            except BudgetExceededError as e:
                with self._lock:
                    self.exception = e
                self._stop.set()
                raise
            finally:
                self._breach_done.set()
        elif other_breaching:
            # The other thread is saving and stopping; don't run another step meanwhile.
            self._breach_done.wait(self.save_timeout + 60)
            with self._lock:
                if self.exception is not None:
                    raise self.exception
        return usage

    def percent_used(self, usage: UsageSnapshot) -> float:
        """Highest percent used across the dollar and token limits."""
        pct = 0.0
        if self.max_budget_usd:
            pct = max(pct, 100 * usage.total_usd / self.max_budget_usd)
        if self.max_billed_tokens:
            pct = max(pct, 100 * usage.total_tokens / self.max_billed_tokens)
        return pct

    def limit_text(self) -> str:
        """Human-readable limits, e.g. ``$5.00 / 1,000,000 tokens``."""
        parts = []
        if self.max_budget_usd is not None:
            parts.append(f"${self.max_budget_usd:.2f}")
        if self.max_billed_tokens is not None:
            parts.append(f"{self.max_billed_tokens:,} tokens")
        return " / ".join(parts)

    # ── actions ──────────────────────────────────────────────────────────────

    def _spent(self, usage: UsageSnapshot) -> str:
        """'$S (T tokens, ' when priced, else 'T tokens (' for a token budget with no price loaded."""
        if self.max_budget_usd is not None or self._priced:
            return f"${usage.total_usd:.4f} ({usage.total_tokens:,} tokens, "
        return f"{usage.total_tokens:,} tokens ("

    def _warn(self, threshold: float, pct: float, usage: UsageSnapshot) -> None:
        msg = (
            f"budget {threshold:g}% reached: step {self.steps_done} | spent {self._spent(usage)}"
            f"{pct:.0f}% of {self.limit_text()}) | {usage.describe_step()}"
        )
        self.log(msg)
        self._emit("Warning" if threshold < 100 else "Breach", threshold, usage, msg)

    def _emit(self, kind: str, threshold: float, usage: UsageSnapshot, message: str) -> None:
        if self.eventbridge_bus is None:
            return
        detail = {
            "kind": kind,
            "thresholdPercent": threshold,
            "trainingSessionName": usage.session_name,
            "step": self.steps_done,
            "spentUsd": round(usage.total_usd, 6),
            "tokens": usage.tokens,
            "maxBudgetUsd": self.max_budget_usd,
            "maxBilledTokens": self.max_billed_tokens,
            "message": message,
        }
        entry = {
            "Source": self.event_source,
            "DetailType": DETAIL_TYPE,
            "Detail": json.dumps(detail),
            "EventBusName": self.eventbridge_bus,
        }
        try:
            resp = self._events_client().put_events(Entries=[entry])
            if resp.get("FailedEntryCount"):
                self.log(f"EventBridge PutEvents failed: {resp['Entries']}")
        except Exception as e:  # the guard must still stop the session if the bus is misconfigured
            self.log(f"EventBridge PutEvents raised {type(e).__name__}: {e}")

    def _events_client(self):
        with self._events_lock:  # _emit runs on both the loop thread and the background thread
            if self._events is None:
                import boto3

                self._events = boto3.client("events", region_name=self.meter.region)
            return self._events

    def _breach(self, pct: float, usage: UsageSnapshot) -> None:
        reason = (
            f"BudgetExceeded: spent {self._spent(usage)}{pct:.0f}%) >= {self.limit_text()} "
            f"after step {self.steps_done}"
        )
        if self.on_breach == "warn":
            return
        saved = None
        if self.on_breach == "save_and_stop":
            try:
                saved = (
                    self.training_client.save_state(description=f"budget {reason}")
                    .result(timeout=self.save_timeout)
                    .model_package_arn
                )
                self.log(f"saved state before stop: {saved}")
            except Exception as e:
                self.log(
                    f"save_state before stop failed ({type(e).__name__}: {e}); stopping anyway"
                )
        if self.on_breach in ("save_and_stop", "stop"):
            self.service_client.stop_session(self.meter.session_name)
            reason += "; session stopped"
        raise BudgetExceededError(reason, saved, usage.total_usd, usage)
