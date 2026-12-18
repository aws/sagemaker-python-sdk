"""Client-side budget features for SageMaker Training Sessions (composition over the public SDK).

Start with ``estimate_cost(RunConfig)``: one call, the training config in, a range or a maximum out. The
functions below it (``estimate_max_cost``, ``estimate_sft_cost``, ``estimate_from_pilot``, ``run_pilot``) are what it
dispatches to.
"""

from .estimate import (
    CostEstimate,
    PilotEstimate,
    SftCostEstimate,
    MaxCost,
    estimate_from_pilot,
    estimate_sft_cost,
    estimate_max_cost,
)
from .exceptions import BudgetError, BudgetExceededError, PricingUnavailableError
from .guard import BudgetGuard
from .logger import SpendLogger
from .pilot import PilotRun, run_pilot
from .pricing import Prices, get_prices
from .surface import Estimate, RunConfig, estimate_cost
from .usage import Projection, UsageSnapshot, project_cost, read_usage

__all__ = [
    "BudgetError",
    "BudgetExceededError",
    "BudgetGuard",
    "CostEstimate",
    "Estimate",
    "PilotEstimate",
    "PilotRun",
    "Prices",
    "PricingUnavailableError",
    "Projection",
    "RunConfig",
    "SftCostEstimate",
    "SpendLogger",
    "MaxCost",
    "UsageSnapshot",
    "estimate_cost",
    "estimate_from_pilot",
    "estimate_sft_cost",
    "estimate_max_cost",
    "get_prices",
    "project_cost",
    "read_usage",
    "run_pilot",
]
