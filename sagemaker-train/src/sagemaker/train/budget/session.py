"""Estimates for training sessions, from the clients the customer already holds.

``ServiceClient.estimate_cost`` answers before a session exists. ``TrainingClient.run_pilot`` samples the planned
loop on the session and trains nothing. ``TrainingClient.estimate_cost`` gives the maximum (with a dataset), a range
from a pilot, or a range from the session's own billed usage after real steps. A session has no stored loop
config, so the loop shape (prompts per step, rollouts per prompt, steps, max_tokens) is stated once on the call.
"""

from __future__ import annotations

from typing import Any, Iterable

from .pilot import PilotRun, run_pilot
from .surface import Estimate, RunConfig, estimate_cost


def _config(
    base_model,
    region,
    dataset,
    method,
    epochs,
    prompts_per_step,
    rollouts_per_prompt,
    steps,
    max_tokens,
    max_turns,
    context_limit,
) -> RunConfig:
    return RunConfig(
        base_model=base_model,
        method=method,
        dataset=list(dataset) if dataset is not None else [],
        epochs=epochs,
        prompts_per_step=prompts_per_step,
        rollouts_per_prompt=rollouts_per_prompt,
        steps=steps,
        max_tokens=max_tokens,
        max_turns=max_turns,
        context_limit=context_limit,
        region=region or "us-west-2",
        billing="session",
    )


def estimate_new_session_cost(
    service_client,
    base_model: str,
    *,
    dataset: Iterable[Any],
    method: str = "rl",
    epochs: int = 1,
    prompts_per_step: int | None = None,
    rollouts_per_prompt: int | None = None,
    steps: int | None = None,
    max_tokens: int | None = None,
    max_turns: int = 1,
    context_limit: int | None = None,
    max_budget_usd: float | None = None,
    **kwargs,
) -> Estimate:
    """See ``ServiceClient.estimate_cost``."""
    if (
        "tokenizer" not in kwargs
        and "hub_client" not in kwargs
        and hasattr(service_client, "_get_hub_client")
    ):
        kwargs["hub_client"] = service_client._get_hub_client()
    cfg = _config(
        base_model,
        getattr(service_client, "_region", None),
        dataset,
        method,
        epochs,
        prompts_per_step,
        rollouts_per_prompt,
        steps,
        max_tokens,
        max_turns,
        context_limit,
    )
    return estimate_cost(cfg, max_budget_usd=max_budget_usd, **kwargs)


def estimate_session_cost(
    training_client,
    *,
    prompts_per_step: int,
    rollouts_per_prompt: int,
    steps: int,
    max_tokens: int,
    dataset: Iterable[Any] | None = None,
    pilot: PilotRun | None = None,
    steps_done: int | None = None,
    max_turns: int = 1,
    context_limit: int | None = None,
    max_budget_usd: float | None = None,
    **kwargs,
) -> Estimate:
    """See ``TrainingClient.estimate_cost``."""
    svc = getattr(training_client, "_service_client", None)
    cfg = _config(
        training_client._base_model,
        getattr(svc, "_region", None),
        dataset,
        "rl",
        1,
        prompts_per_step,
        rollouts_per_prompt,
        steps,
        max_tokens,
        max_turns,
        context_limit,
    )
    if pilot is not None:
        return estimate_cost(cfg, pilot=pilot, max_budget_usd=max_budget_usd, **kwargs)
    if steps_done is not None:
        return estimate_cost(
            cfg,
            session=training_client,
            steps_done=steps_done,
            service_client=svc,
            max_budget_usd=max_budget_usd,
            **kwargs,
        )
    if dataset is None:
        raise ValueError(
            "There's nothing to estimate from yet. Pass dataset= for the most the run can cost before training, "
            "pilot= (the result of run_pilot) for a more accurate range, or steps_done= after some training "
            "steps to estimate from what the session has billed so far."
        )
    if "tokenizer" not in kwargs and hasattr(training_client, "get_tokenizer"):
        kwargs["tokenizer"] = training_client.get_tokenizer()
    return estimate_cost(cfg, max_budget_usd=max_budget_usd, **kwargs)


def run_session_pilot(training_client, dataset: Iterable[Any], **kwargs) -> PilotRun:
    """See ``TrainingClient.run_pilot``."""
    if "tokenizer" not in kwargs and hasattr(training_client, "get_tokenizer"):
        kwargs["tokenizer"] = training_client.get_tokenizer()
    kwargs.setdefault("service_client", getattr(training_client, "_service_client", None))
    return run_pilot(training_client, dataset, **kwargs)


__all__ = ["estimate_new_session_cost", "estimate_session_cost", "run_session_pilot"]
