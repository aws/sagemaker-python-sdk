"""Pre-run token and cost estimates."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from .pricing import DIMS, Prices, get_prices
from .usage import (
    AGGREGATION_LAG_NOTE,
    SERVICE_STEP_SOURCE,
    UsageSnapshot,
    project,
    project_cost,
    proven_steps,
)

LABEL = "at list price"
NOT_INCLUDED = (
    "Not included: S3 storage of checkpoints and saved weights, KMS, data transfer, any compute "
    "outside the training session (your rollout/agent environment), and taxes. Prices are public "
    "list prices at the time of the call; private pricing is not reflected unless passed in."
)
NOT_A_GUARANTEE = (
    "Your bill can be higher or lower than the estimate, mostly because response lengths change as the model "
    "trains. An estimate is not a guarantee."
)
BEFORE_TRAINING_NOTE = (
    "This estimate uses response lengths from before training. Responses get longer or shorter as the model "
    "learns, so estimate again after about 5 training steps for a number to plan with."
)
TOKEN_ASSUMPTIONS = (
    "This is the most the run can bill: every response is priced at max_tokens. Responses are usually much "
    "shorter, so the bill lands below this figure. Use it to choose a max_tokens you can afford; run a pilot "
    "(run_pilot) and estimate_from_pilot for an estimate.",
    "Only known_share of the maximum comes from your prompts (prompt tokens appear in prefill and again in train); "
    "the rest scales with max_tokens.",
    "Prompt tokens include the model's chat template around each prompt when the tokenizer ships one "
    "(chat_template=True). A loop that renders prompts differently differs by a few tokens per prompt.",
    "Training tokens = prefill + sample for single-turn loops. A session loop that trains on a different set "
    "is billed for whatever it passes to forward_backward.",
    "An agent makes several model calls per rollout, each reading the conversation so far, so the single-turn "
    "figure is not a maximum for it. Pass max_calls_per_rollout and context_limit: the maximum then prices every "
    "call at a full context and is loose by design.",
)


@dataclass(frozen=True)
class MaxCost:
    """The most a run can bill at the given response cap (and call and context limits for an agent loop)."""

    tokens: dict
    per_response_token: dict
    rows: int = 0
    mean_prompt_tokens: int = 0
    known_share: float = 0.0
    agent: bool = False
    assumptions: tuple = TOKEN_ASSUMPTIONS


def _step_tokens(
    rollouts_per_step: int, prompt_tokens: int, response_tokens: int, steps: int
) -> dict:
    prefill = rollouts_per_step * prompt_tokens * steps
    sample = rollouts_per_step * response_tokens * steps
    train = prefill + sample
    return {"prefill": prefill, "sample": sample, "train": train, "total": prefill + sample + train}


def _agent_ceiling(rollouts: int, calls: int, context_limit: int, response_per_call: int) -> dict:
    prefill = rollouts * calls * context_limit
    sample = rollouts * calls * response_per_call
    train = rollouts * context_limit
    return {"prefill": prefill, "sample": sample, "train": train, "total": prefill + sample + train}


def estimate_max_cost(
    base_model: str,
    dataset: Iterable[Any],
    prompts_per_step: int,
    rollouts_per_prompt: int,
    steps: int,
    max_tokens: int,
    *,
    chat_template: bool = True,
    max_calls_per_rollout: int | None = None,
    context_limit: int | None = None,
    tokenizer=None,
    hub_client=None,
    hf_model_id: str | None = None,
) -> MaxCost:
    """Ceiling mode: tokenize the dataset's prompts and price the run with every response at ``max_tokens``.

    Single-turn (default): one model call per rollout, train = prefill + sample. Agent loops pass
    ``max_calls_per_rollout`` and ``context_limit`` and get ``max_calls_per_rollout`` calls of ``context_limit`` +
    ``max_tokens`` per rollout and one ``context_limit`` of training tokens. Nothing here is an estimate of
    what the run will bill; for that run a short pilot and call ``estimate_from_pilot``.
    """
    if min(prompts_per_step, rollouts_per_prompt, steps) < 1:
        raise ValueError("prompts_per_step, rollouts_per_prompt and steps must be >= 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    agent = max_calls_per_rollout is not None or context_limit is not None
    if agent and (max_calls_per_rollout is None or context_limit is None):
        raise ValueError("the agent maximum needs both max_calls_per_rollout and context_limit")
    if agent and min(max_calls_per_rollout, context_limit) < 1:
        raise ValueError("max_calls_per_rollout and context_limit must be >= 1")
    tok = (
        tokenizer if tokenizer is not None else _load_tokenizer(base_model, hub_client, hf_model_id)
    )
    rows = total = 0
    for row in dataset:
        prompt, _ = _row_texts(row, tok, template_prompt=chat_template)
        total += _encode(tok, prompt)
        rows += 1
    if rows == 0:
        raise ValueError("the dataset has no rows")
    prompt_tokens = round(total / rows)
    per_step = prompts_per_step * rollouts_per_prompt
    n = per_step * steps
    if agent:
        return MaxCost(
            tokens=_agent_ceiling(n, max_calls_per_rollout, context_limit, max_tokens),
            per_response_token={"sample": per_step * max_calls_per_rollout, "train": 0},
            rows=rows,
            mean_prompt_tokens=prompt_tokens,
            known_share=0.0,
            agent=True,
        )
    denominator = prompt_tokens + max_tokens
    return MaxCost(
        tokens=_step_tokens(per_step, prompt_tokens, max_tokens, steps),
        per_response_token={"sample": per_step, "train": per_step},
        rows=rows,
        mean_prompt_tokens=prompt_tokens,
        known_share=prompt_tokens / denominator,
    )


@dataclass(frozen=True)
class CostEstimate:
    """Tokens and USD at list price, per billed dimension and in total, for a planned run."""

    base_model: str
    region: str
    prices: Prices
    tokens: dict
    usd: dict
    label: str = LABEL
    not_included: str = NOT_INCLUDED
    assumptions: tuple = ()

    def summary(self) -> str:
        """One-line summary of the estimate."""
        dims = ", ".join(f"{d} {self.tokens[d]:,} tok = {_usd(self.usd[d])}" for d in DIMS)
        return f"{self.base_model} ({self.region}): {dims}; total {_usd(self.usd['total'])} {self.label}"


def _usd(x: float) -> str:
    return f"${x:.2f}" if x >= 1 else f"${x:.4f}"


@dataclass(frozen=True)
class SftCostEstimate(CostEstimate):
    """Exact SFT cost from tokenizing every row of the dataset, with the counts it was built from."""

    rows: int = 0
    epochs: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_epoch: int = 0
    tokenizer_name: str = ""
    assumptions: tuple = field(default=())


def _resolve_prices(
    base_model, region, prices, price_per_1m, pricing_client, kind="session"
) -> Prices:
    if prices is not None:
        return prices
    return get_prices(
        base_model,
        region=region,
        pricing_client=pricing_client,
        price_per_1m=price_per_1m,
        kind=kind,
    )


def _price(tokens: dict, prices: Prices) -> dict:
    usd = {d: tokens[d] * prices.per_token(d) for d in DIMS}
    usd["total"] = sum(usd.values())
    return usd


def _token_dict(tokens: MaxCost | Mapping[str, int]) -> dict:
    src = tokens.tokens if isinstance(tokens, MaxCost) else tokens
    out = {d: int(src[d]) for d in DIMS}
    if any(v < 0 for v in out.values()):
        raise ValueError("token counts must be >= 0")
    return out


def estimate_cost(
    base_model: str,
    tokens: MaxCost | Mapping[str, int],
    region: str = "us-west-2",
    *,
    prices: Prices | None = None,
    price_per_1m: dict | None = None,
    pricing_client=None,
) -> CostEstimate:
    """Price a maximum or a prefill/sample/train dict at list price."""
    toks = _token_dict(tokens)
    prices = _resolve_prices(base_model, region, prices, price_per_1m, pricing_client)
    assumptions = tokens.assumptions if isinstance(tokens, MaxCost) else ()
    return CostEstimate(
        base_model=base_model,
        region=region,
        prices=prices,
        tokens=toks,
        usd=_price(toks, prices),
        assumptions=assumptions,
    )


# ── RL measured pilot (mode C) ────────────────────────────────────────────────

DEFAULT_MARGIN = 1.5
PILOT_ASSUMPTIONS = (
    "Expected scales the measured tokens per step to planned_steps; high is expected x margin (default 1.5).",
    "Answer length can change as training runs, so re-estimate on the running session or job around step 5 for "
    "the figure to plan on. max_tokens bounds the sample side; the maximum puts every remaining response at it.",
    AGGREGATION_LAG_NOTE + " Read the pilot a minute after its last step, or pass tokens_per_step.",
)
PILOT_RUN_ASSUMPTIONS = PILOT_ASSUMPTIONS[:2] + (
    "A pilot that trains nothing reads the base model, before training changes how long it answers. Use it to "
    "decide whether to start; call estimate_from_pilot again on the running session around step 5 for the figure "
    "to plan on.",
    "A pilot is only as accurate as its likeness to your loop: render prompts the way the loop does (prompt_fn), "
    "and use the same sampling parameters and call shape.",
    "The pilot trains nothing, so its train tokens are derived, not measured: train = prompt + response per "
    "rollout, as single-turn loops are billed. For an agent loop (several calls per rollout, turns merged into "
    "one training sequence) that does not hold; estimate from a real training step instead.",
    "Spent so far is the pilot's own sampling (prefill + sample for the sampled rollouts) from the tokens it sent "
    "and received; the service's BillableTokenUsage, when the pilot could read it, lags by about a minute and is "
    "kept on the PilotRun as a cross-check. Prefill is billed once per sample call, so the projection assumes the "
    "real loop makes calls of the same shape (same num_samples) as the pilot.",
)


@dataclass(frozen=True)
class PilotEstimate:
    """``project_cost`` output in the estimate shape: expected, high (margin), maximum, spent so far."""

    expected: CostEstimate
    high: CostEstimate
    bound: CostEstimate | None
    spent: UsageSnapshot
    steps_measured: int
    planned_steps: int
    margin: float = DEFAULT_MARGIN
    measured_response_tokens: float | None = None
    rollouts_measured: int | None = None
    steps_source: str = "caller"
    label: str = LABEL
    not_included: str = NOT_INCLUDED
    assumptions: tuple = PILOT_ASSUMPTIONS

    def summary(self) -> str:
        """Multi-line summary of the expected cost and its range."""
        e = self.expected
        basis = (
            f"{self.rollouts_measured} sampled rollouts, no training step"
            if self.steps_measured == 0 and self.rollouts_measured is not None
            else f"{self.steps_measured} measured steps"
        )
        lines = [
            f"Estimate for {e.base_model} ({e.region}), {self.planned_steps} steps (based on {basis})"
        ]
        for d in DIMS:
            lines.append(f"  {d.capitalize():<10} {_usd(e.usd[d])}")
        lines.append(
            f"  Expected   {_usd(e.usd['total'])}   High {_usd(self.high.usd['total'])} "
            f"({self.margin:g}x margin)"
        )
        if self.bound is not None:
            lines.append(
                f"  Max        {_usd(self.bound.usd['total'])} if every response reaches max_tokens"
            )
        lines.append(f"  Spent so far {_usd(self.spent.total_usd)} {self.label}")
        if self.steps_measured == 0:
            lines.append(f"  {BEFORE_TRAINING_NOTE}")
        lines.append(f"  {self.not_included}")
        lines.append(f"  {NOT_A_GUARANTEE}")
        return "\n".join(lines)


def estimate_from_pilot(
    target: Any,
    planned_steps: int,
    steps_done: int | None = None,
    *,
    margin: float = DEFAULT_MARGIN,
    max_tokens: int | None = None,
    rollouts_per_step: int | None = None,
    calls_per_rollout: int = 1,
    prompts_per_step: int | None = None,
    rollouts_per_prompt: int | None = None,
    service_client=None,
    **project_kwargs,
) -> PilotEstimate:
    """Run a few steps of the real loop, then project the full run from the billed tokens.

    ``target``, ``steps_done`` and ``service_client`` are as for ``project_cost``. ``max_tokens`` with
    ``rollouts_per_step`` (prompts x rollouts per prompt, per step) adds the maximum: measured prefill, every
    response at the cap. Unless the step count came from the service, the projection divides by at least the
    steps the billed sample tokens prove (``rollouts_per_step x calls_per_rollout`` responses a step, none above
    ``max_tokens``), since the usage can already include sampling for the step after ``steps_done``.

    ``target`` may also be the ``PilotRun`` a ``run_pilot`` pilot returned. The pilot sampled without training, so
    the planned loop's shape comes from ``prompts_per_step`` and ``rollouts_per_prompt``; the maximum uses the pilot's
    ``max_tokens``; train tokens are derived as prompt + response per rollout (single-turn loops).
    """
    if margin < 1:
        raise ValueError("margin must be >= 1")
    if hasattr(target, "sample_calls") and hasattr(target, "mean_response_tokens"):
        return _estimate_from_pilot_run(
            target,
            planned_steps,
            prompts_per_step,
            rollouts_per_prompt,
            margin,
            prices=project_kwargs.get("prices"),
        )
    if (max_tokens is None) != (rollouts_per_step is None):
        raise ValueError("max_tokens and rollouts_per_step go together")
    p = project_cost(
        target, planned_steps, steps_done, service_client=service_client, **project_kwargs
    )
    if p.usage.total_tokens <= 0:
        raise ValueError(
            "no billed tokens yet; usage updates about once a minute, retry after the first step completes"
        )
    if max_tokens is not None and p.steps_source != SERVICE_STEP_SOURCE:
        proven = proven_steps(p.usage, rollouts_per_step * calls_per_rollout, max_tokens)
        if p.steps_done < proven <= planned_steps:
            source = f"{p.steps_source}; billed sample tokens cover at least {proven} steps"
            p = replace(
                project(p.usage, proven, planned_steps, source),
                prices=p.prices,
                base_model=p.base_model,
                region=p.region,
            )
    prices, model, region = p.prices, p.base_model, p.region

    def cost(toks: Mapping[str, int]) -> CostEstimate:
        t = _token_dict(toks)
        return CostEstimate(
            base_model=model,
            region=region,
            prices=prices,
            tokens=t,
            usd=_price(t, prices),
            assumptions=PILOT_ASSUMPTIONS,
        )

    expected = cost(p.projected_tokens)
    high = cost({d: round(p.projected_tokens[d] * margin) for d in DIMS})
    bound = response = None
    if max_tokens is not None:
        response = p.usage.tokens["sample"] / (rollouts_per_step * p.steps_done)
        sample = rollouts_per_step * planned_steps * max_tokens
        bound = cost(
            {
                "prefill": expected.tokens["prefill"],
                "sample": sample,
                "train": expected.tokens["prefill"] + sample,
            }
        )
        if expected.usd["total"] > bound.usd["total"]:
            # The billed usage already passes one response per rollout at the cap: an agent making several
            # calls per rollout, or more steps run than steps_done. That maximum does not hold, so drop it
            # rather than print a range whose low is above its high.
            bound = None
        elif high.usd["total"] > bound.usd["total"]:
            high = bound
    return PilotEstimate(
        expected=expected,
        high=high,
        bound=bound,
        spent=p.usage,
        steps_measured=p.steps_done,
        planned_steps=planned_steps,
        margin=margin,
        measured_response_tokens=response,
        steps_source=p.steps_source,
    )


def _estimate_from_pilot_run(
    pilot: Any,
    planned_steps: int,
    prompts_per_step: int | None,
    rollouts_per_prompt: int | None,
    margin: float,
    *,
    prices: Prices | None,
) -> PilotEstimate:
    if planned_steps < 1:
        raise ValueError("planned_steps must be >= 1")
    if (
        prompts_per_step is None
        or rollouts_per_prompt is None
        or min(prompts_per_step, rollouts_per_prompt) < 1
    ):
        raise ValueError(
            "a pilot needs the planned loop shape: prompts_per_step and rollouts_per_prompt (>= 1)"
        )
    prices = prices or pilot.prices
    if prices is None:
        raise ValueError("need prices: pass prices here or to run_pilot")
    model, region = pilot.base_model, pilot.region
    n = prompts_per_step * rollouts_per_prompt * planned_steps

    def cost(toks: Mapping[str, int]) -> CostEstimate:
        t = _token_dict(toks)
        return CostEstimate(
            base_model=model,
            region=region,
            prices=prices,
            tokens=t,
            usd=_price(t, prices),
            assumptions=PILOT_RUN_ASSUMPTIONS,
        )

    prefill = round(n * pilot.mean_prompt_tokens)
    sample = round(n * pilot.mean_response_tokens)
    train_prompt = round(n * pilot.mean_call_prompt_tokens)
    expected = cost({"prefill": prefill, "sample": sample, "train": train_prompt + sample})
    high = cost({d: round(expected.tokens[d] * margin) for d in DIMS})
    cap_sample = n * pilot.max_tokens
    bound = cost({"prefill": prefill, "sample": cap_sample, "train": train_prompt + cap_sample})
    if high.usd["total"] > bound.usd["total"]:
        high = bound
    spent = pilot.measured_usage(prices)
    return PilotEstimate(
        expected=expected,
        high=high,
        bound=bound,
        spent=spent,
        steps_measured=0,
        planned_steps=planned_steps,
        margin=margin,
        measured_response_tokens=pilot.mean_response_tokens,
        rollouts_measured=pilot.rollouts,
        assumptions=PILOT_RUN_ASSUMPTIONS,
    )


# ── SFT (mode B) ──────────────────────────────────────────────────────────────

SFT_ASSUMPTIONS = (
    "Training tokens = (prompt + completion tokens) x epochs: every token of every row is processed once per "
    "epoch, with no packing and no truncation. Packing or a max_seq_len changes the count.",
    "An SFT job bills one per-token rate (the FineTuning-SFT SKU for LORA or FULLRANK) on every token processed "
    "per epoch, so the estimate prices the training tokens at that rate and prefill and sample at 0.",
    "SFT on a training session bills the session's prefill and train rates: prefill tokens = prompt tokens x "
    "epochs, the prompt part of each forward_backward datum, and train tokens as above.",
    "Loss masking (weights=0 over the prompt) does not change billing: the service bills tokens processed, not "
    "tokens contributing to the loss.",
    "Sample tokens = 0: SFT does no sampling.",
    "Token counts use the model's HuggingFace tokenizer without special tokens; chat-template overhead (role headers, "
    "BOS/EOS) is counted only when the tokenizer has a chat template and rows use `messages`.",
)


def _load_tokenizer(base_model: str, hub_client, hf_model_id=None):
    from sagemaker.train.training_session._utils import load_tokenizer

    return load_tokenizer(base_model, hub_client, hf_model_id)


def _encode(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


PROMPT_KEYS = ("prompt", "question")
COMPLETION_KEYS = ("completion", "answer")


def _row_texts(
    row: Any, tokenizer, *, need_completion: bool = False, template_prompt: bool = False
) -> tuple[str, str]:
    """Return (prompt text, completion text) for one dataset row.

    Accepts ``prompt``/``completion`` rows, the cookbook's ``question``/``answer`` rows, and ``messages`` rows.
    A token estimate for sampling only needs the prompt; SFT (``need_completion``) needs a completion too.
    With ``template_prompt`` a plain prompt is rendered as one user turn through the tokenizer's chat template,
    which is how an RL loop sends it to the sampler.
    """
    if not isinstance(row, dict):
        raise ValueError(f"dataset rows must be dicts, got {type(row).__name__}")
    prompt_key = next((k for k in PROMPT_KEYS if k in row), None)
    if prompt_key is not None:
        completion_key = next((k for k in COMPLETION_KEYS if k in row), None)
        if need_completion and completion_key is None:
            raise ValueError(
                f"row needs a completion or answer alongside {prompt_key}; keys were {sorted(row)}"
            )
        prompt = str(row[prompt_key])
        if template_prompt and getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return prompt, str(row[completion_key]) if completion_key else ""
    if "messages" in row:
        msgs = list(row["messages"])
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            raise ValueError(
                "messages rows need at least one turn ending with an assistant message"
            )
        prompt_msgs, completion = msgs[:-1], str(msgs[-1]["content"])
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(str(m.get("content", "")) for m in prompt_msgs)
        return prompt, completion
    raise ValueError(
        f"row needs prompt or question (optionally completion or answer), or messages; "
        f"keys were {sorted(row)}"
    )


def estimate_sft_cost(
    base_model: str,
    dataset: Iterable[Any],
    epochs: int = 1,
    region: str = "us-west-2",
    *,
    tokenizer=None,
    hub_client=None,
    hf_model_id: str | None = None,
    prices: Prices | None = None,
    price_per_1m: dict | None = None,
    pricing_client=None,
) -> SftCostEstimate:
    """Tokenize an SFT dataset with the model's tokenizer and price epochs x tokens.

    ``dataset`` is any iterable of dicts with ``prompt``/``completion`` or ``messages`` (a HuggingFace
    ``datasets.Dataset`` works as-is). The tokenizer is resolved the way the SDK does it
    (``_utils.load_tokenizer``: HuggingfaceId from DescribeHubContent, or ``hf_model_id``) unless one is passed.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    tok = (
        tokenizer if tokenizer is not None else _load_tokenizer(base_model, hub_client, hf_model_id)
    )
    rows = prompt_tokens = completion_tokens = 0
    for row in dataset:
        prompt, completion = _row_texts(row, tok, need_completion=True)
        prompt_tokens += _encode(tok, prompt)
        completion_tokens += _encode(tok, completion)
        rows += 1
    if rows == 0:
        raise ValueError("the dataset has no rows")
    per_epoch = prompt_tokens + completion_tokens
    tokens = {"prefill": prompt_tokens * epochs, "sample": 0, "train": per_epoch * epochs}
    prices = _resolve_prices(base_model, region, prices, price_per_1m, pricing_client)
    return SftCostEstimate(
        base_model=base_model,
        region=region,
        prices=prices,
        tokens=tokens,
        usd=_price(tokens, prices),
        rows=rows,
        epochs=epochs,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_per_epoch=per_epoch,
        tokenizer_name=type(tok).__name__,
        assumptions=SFT_ASSUMPTIONS,
    )
