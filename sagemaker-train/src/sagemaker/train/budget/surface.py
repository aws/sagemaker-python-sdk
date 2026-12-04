"""One estimate call that takes the training config.

``estimate_cost(config)`` answers with what can be known: SFT is exact from the dataset; RL before launch is the
most the run can bill at its ``max_tokens``; RL with a pilot or a running session is a range. The customer passes
the config they train with (``RunConfig.from_args`` for a cookbook recipe, ``from_job_config`` for an RFT job) and
never retypes its numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from . import estimate as _est
from .estimate import CostEstimate, PilotEstimate, SftCostEstimate, MaxCost
from .pricing import Prices

# field names as the cookbook recipes (argparse) and RFT job hyperparameters spell them
_ARGS_FIELDS = {
    "prompts_per_step": "batch_size",
    "rollouts_per_prompt": "responses_per_prompt",
    "steps": "max_steps",
    "max_tokens": "max_tokens",
    "max_turns": "max_turns",
    "epochs": "epochs",
}
_JOB_FIELDS = {
    "prompts_per_step": "global_batch_size",
    "rollouts_per_prompt": "group_size",
    "steps": "max_steps",
    "max_tokens": "sampling_max_tokens",
    "max_turns": "max_turns",
    "epochs": "max_epochs",
}
_UNSET_CONTEXT = (
    10**12
)  # HF tokenizers report an absurd model_max_length when the model card sets none


@dataclass
class RunConfig:
    """What the run will do, in the loop's own terms."""

    base_model: str
    method: str  # "rl" or "sft"
    dataset: Iterable[Any]
    epochs: int = 1
    prompts_per_step: int | None = None
    rollouts_per_prompt: int | None = None
    steps: int | None = None
    max_tokens: int | None = None
    max_turns: int = 1
    context_limit: int | None = None
    region: str = "us-west-2"
    chat_template: bool = True
    # How the run is billed (see pricing.SKU): "session" (training session), "mtrl_job" (multi-turn RFT job),
    # "sft_job_lora" or "sft_job_fullrank" (SFT job).
    billing: str = "session"

    @classmethod
    def from_args(cls, args: Any, *, dataset: Iterable[Any], method: str = "rl") -> "RunConfig":
        """From a cookbook recipe's parsed arguments (``--batch_size``, ``--responses_per_prompt``, ...)."""
        kw = {
            k: getattr(args, a)
            for k, a in _ARGS_FIELDS.items()
            if getattr(args, a, None) is not None
        }
        base = getattr(args, "base_model_arn", None) or getattr(args, "base_model")
        return cls(
            base_model=base,
            method=method,
            dataset=dataset,
            region=getattr(args, "region", "us-west-2"),
            **kw,
        )

    @classmethod
    def from_job_config(
        cls,
        base_model: str,
        hyperparameters: dict,
        *,
        dataset: Iterable[Any],
        method: str = "rl",
        region: str = "us-west-2",
        billing: str = "mtrl_job",
    ) -> "RunConfig":
        """From an RFT/MTRL job's hyperparameters (``global_batch_size``, ``group_size``, ``sampling_max_tokens``)."""
        kw = {
            k: int(hyperparameters[a])
            for k, a in _JOB_FIELDS.items()
            if hyperparameters.get(a) not in (None, "")
        }
        c = cls(
            base_model=base_model,
            method=method,
            dataset=dataset,
            region=region,
            billing=billing,
            **kw,
        )
        if method == "rl" and None in (
            c.prompts_per_step,
            c.rollouts_per_prompt,
            c.steps,
            c.max_tokens,
        ):
            missing = [
                a
                for k, a in _JOB_FIELDS.items()
                if getattr(c, k) is None and k != "max_turns" and k != "epochs"
            ]
            raise ValueError(f"job hyperparameters are missing {missing}")
        return c


@dataclass(frozen=True)
class Estimate:
    """The answer in one shape: a range when measured, a maximum always, and whether it fits the budget."""

    kind: str  # "exact", "max" or "range"
    low: float | None
    high: float | None
    max: float | None
    detail: SftCostEstimate | MaxCost | PilotEstimate
    base_model: str
    max_tokens: int | None = None
    max_budget_usd: float | None = None
    fits_budget: bool | None = None
    label: str = _est.LABEL
    assumptions: tuple = field(default=())
    billing: str = "session"

    def _pilot_hint(self) -> str:
        if self.billing == "session":
            return (
                "For a more accurate range, run a pilot (TrainingClient.run_pilot, or --pilot_samples on a "
                "recipe)."
            )
        return (
            "For a more accurate range, start a pilot job with max_steps=1 and the smallest batch, then "
            "estimate from it."
        )

    def summary(self) -> str:
        """One-line summary of the estimate."""
        if self.kind == "exact":
            d = self.detail
            line = (
                f"Estimated ${self.low:.2f} {self.label} (SFT, {d.rows} rows x {d.epochs} epochs)."
            )
        elif self.kind == "max":
            line = (
                f"Max ${self.max:.2f} {self.label} if every response reaches max_tokens={self.max_tokens}. "
                + self._pilot_hint()
            )
        else:
            line = f"Estimated ${self.low:.2f}-${self.high:.2f} {self.label}."
            if (
                self.max is not None
            ):  # dropped when the billed usage already passes it (agent loops)
                line += f" Max ${self.max:.2f} at max_tokens={self.max_tokens}."
            if self.detail.steps_measured == 0:
                line += f" {_est.BEFORE_TRAINING_NOTE}"
        if self.max_budget_usd is not None:
            if self.fits_budget:
                tail = (
                    "" if self.max is None or self.max <= self.max_budget_usd else " (max does not)"
                )
                line += f" Fits the ${self.max_budget_usd:.2f} budget{tail}."
            else:
                line += f" Exceeds the ${self.max_budget_usd:.2f} budget."
        return line


def _resolve_context_limit(config: RunConfig, tok) -> int:
    if config.context_limit:
        return config.context_limit
    n = getattr(tok, "model_max_length", None)
    if isinstance(n, int) and 0 < n < _UNSET_CONTEXT:
        return n
    raise ValueError(
        "Your agent makes more than one model call per rollout (max_turns > 1), so we need the most tokens "
        "each call can hold. The tokenizer doesn't report this, so pass context_limit=N."
    )


def estimate_cost(
    config: RunConfig | str,
    tokens: Any = None,
    region: str = "us-west-2",
    *,
    pilot: Any = None,
    session: Any = None,
    steps_done: int | None = None,
    max_budget_usd: float | None = None,
    prices: Prices | None = None,
    price_per_1m: dict | None = None,
    pricing_client=None,
    tokenizer=None,
    hub_client=None,
    hf_model_id: str | None = None,
    service_client=None,
    **kw,
) -> Estimate | CostEstimate:
    """Estimate a run from its config.

    Also prices a plain token dict when ``config`` is a base model id and ``tokens`` is the dict.

    ``pilot`` is the ``PilotRun`` a pilot produced; ``session`` (with ``steps_done``) is a running TrainingClient
    or session name after a few real steps; either turns the RL answer into a range. ``max_budget_usd`` sets
    ``fits_budget`` against the range's high (or the max when there is no range).
    """
    if not isinstance(config, RunConfig):
        return _est.estimate_cost(
            config,
            tokens,
            region,
            prices=prices,
            price_per_1m=price_per_1m,
            pricing_client=pricing_client,
        )
    c = config
    resolved = _est._resolve_prices(
        c.base_model, c.region, prices, price_per_1m, pricing_client, kind=c.billing
    )

    def tok():  # only the dataset-reading paths need a tokenizer; a pilot already counted its tokens
        return (
            tokenizer
            if tokenizer is not None
            else _est._load_tokenizer(c.base_model, hub_client, hf_model_id)
        )

    if c.method == "sft":
        d = _est.estimate_sft_cost(
            c.base_model,
            c.dataset,
            epochs=c.epochs,
            region=c.region,
            tokenizer=tok(),
            prices=resolved,
        )
        total = d.usd["total"]
        return _fit(
            Estimate(
                "exact",
                total,
                total,
                total,
                d,
                c.base_model,
                assumptions=d.assumptions,
                billing=c.billing,
            ),
            max_budget_usd,
        )
    if c.method != "rl":
        raise ValueError("method must be 'rl' or 'sft'")
    if None in (c.prompts_per_step, c.rollouts_per_prompt, c.steps, c.max_tokens):
        raise ValueError(
            "an RL estimate needs prompts_per_step, rollouts_per_prompt, steps and max_tokens"
        )
    if pilot is not None or session is not None:
        target = pilot if pilot is not None else session
        d = _est.estimate_from_pilot(
            target,
            planned_steps=c.steps,
            steps_done=steps_done,
            prompts_per_step=c.prompts_per_step,
            rollouts_per_prompt=c.rollouts_per_prompt,
            max_tokens=None if pilot is not None else c.max_tokens,
            rollouts_per_step=(
                None if pilot is not None else c.prompts_per_step * c.rollouts_per_prompt
            ),
            calls_per_rollout=c.max_turns,
            service_client=service_client,
            prices=resolved,
            **kw,
        )
        mx = d.bound.usd["total"] if d.bound is not None else None
        return _fit(
            Estimate(
                "range",
                d.expected.usd["total"],
                d.high.usd["total"],
                mx,
                d,
                c.base_model,
                max_tokens=c.max_tokens,
                assumptions=d.assumptions,
                billing=c.billing,
            ),
            max_budget_usd,
        )
    t = tok()
    agent_kw = {}
    if c.max_turns > 1:
        agent_kw = dict(
            max_calls_per_rollout=c.max_turns, context_limit=_resolve_context_limit(c, t)
        )
    te = _est.estimate_max_cost(
        c.base_model,
        c.dataset,
        prompts_per_step=c.prompts_per_step,
        rollouts_per_prompt=c.rollouts_per_prompt,
        steps=c.steps,
        max_tokens=c.max_tokens,
        chat_template=c.chat_template,
        tokenizer=t,
        **agent_kw,
    )
    mx = _est._price(_est._token_dict(te), resolved)["total"]
    return _fit(
        Estimate(
            "max",
            None,
            None,
            mx,
            te,
            c.base_model,
            max_tokens=c.max_tokens,
            assumptions=te.assumptions,
            billing=c.billing,
        ),
        max_budget_usd,
    )


def _fit(e: Estimate, max_budget_usd: float | None) -> Estimate:
    if max_budget_usd is None:
        return e
    figure = e.high if e.high is not None else e.max
    return Estimate(
        **{**e.__dict__, "max_budget_usd": max_budget_usd, "fits_budget": figure <= max_budget_usd}
    )


__all__ = ["Estimate", "RunConfig", "estimate_cost"]
