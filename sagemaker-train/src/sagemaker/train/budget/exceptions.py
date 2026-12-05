"""Typed errors raised by sagemaker.train.budget."""

from __future__ import annotations


class BudgetError(Exception):
    """Base class for budget errors."""


class PricingUnavailableError(BudgetError, LookupError):
    """No list price could be read for a model in a region.

    The message is ``"<reason> <hint>"``, both full sentences. ``hint`` tells the caller how to proceed without a
    list price: pass your own prices with ``price_per_1m={"prefill": .., "sample": .., "train": ..}`` (for example
    private pricing, or a model the Price List does not list yet). Raised from a budget monitor, the hint also
    offers a token budget (``max_billed_tokens=N``).
    """

    hint = (
        "Pass your own prices with price_per_1m={'prefill': .., 'sample': .., 'train': ..} "
        "(USD per 1M tokens)."
    )

    def __init__(self, message: str, hint: str | None = None) -> None:
        self.reason = message
        if hint is not None:
            self.hint = hint
        super().__init__(f"{message} {self.hint}")


class BudgetExceededError(BudgetError):
    """Raised by BudgetGuard once spend reaches the budget and the session was handled.

    Attributes:
        stop_reason: What the guard did and why (``"BudgetExceeded: $0.0512 >= $0.05 ..."``).
        last_saved_state_path: Model package ARN of the ``save_state`` the guard took
            before stopping, or ``None`` when no save happened (``on_breach`` without save,
            or the save failed).
        spent_usd: Spend at list price when the breach was detected.
        usage: The ``UsageSnapshot`` the decision was made on.
    """

    def __init__(
        self, stop_reason: str, last_saved_state_path, spent_usd: float, usage=None
    ) -> None:
        super().__init__(stop_reason)
        self.stop_reason = stop_reason
        self.last_saved_state_path = last_saved_state_path
        self.spent_usd = spent_usd
        self.usage = usage
