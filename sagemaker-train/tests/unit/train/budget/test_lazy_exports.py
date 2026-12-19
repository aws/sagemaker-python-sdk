"""The main budget names import from ``sagemaker.train``, like the training session clients."""

import pytest

import sagemaker.train
from sagemaker.train import budget

NAMES = [
    "estimate_cost",
    "RunConfig",
    "Estimate",
    "run_pilot",
    "PilotRun",
    "project_cost",
    "BudgetGuard",
    "SpendLogger",
    "BudgetExceededError",
]


@pytest.mark.parametrize("name", NAMES)
def test_budget_name_is_importable_from_sagemaker_train(name):
    assert getattr(sagemaker.train, name) is getattr(budget, name)


def test_from_import_works():
    from sagemaker.train import BudgetGuard, estimate_cost

    assert BudgetGuard is budget.BudgetGuard
    assert estimate_cost is budget.estimate_cost


def test_unknown_name_still_raises_attribute_error():
    with pytest.raises(AttributeError):
        getattr(sagemaker.train, "not_a_budget_name")
