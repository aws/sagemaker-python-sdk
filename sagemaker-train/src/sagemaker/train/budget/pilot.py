"""run_pilot: a sample-only pilot on the real session, measured for estimate_from_pilot. Trains nothing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from .estimate import _load_tokenizer, _row_texts
from .pricing import DIMS, Prices
from .usage import SessionMeter, UsageSnapshot

DEFAULT_SAMPLING = {"temperature": 1.0}


@dataclass(frozen=True)
class PilotRun:
    """What a pilot sampled: enough to project the full run's cost without training a step."""

    session_name: str
    base_model: str
    region: str
    sample_calls: int
    rollouts: int
    prompt_tokens: int
    response_tokens: int
    capped: int
    max_tokens: int
    elapsed_s: float
    usage: UsageSnapshot | None = None
    prices: Prices | None = None
    trained_steps: int = 0

    @classmethod
    def from_tokens(
        cls,
        *,
        session_name: str,
        base_model: str,
        region: str,
        prompt_tokens: int,
        response_tokens: int,
        rollouts: int,
        sample_calls: int,
        max_tokens: int,
        capped: int = 0,
        elapsed_s: float = 0.0,
        prices: Prices | None = None,
    ) -> "PilotRun":
        """Build from tokens a loop counted itself (its own rollouts, run in pilot mode, stopped before training)."""
        if rollouts < 1 or sample_calls < 1:
            raise ValueError("a pilot needs at least one rollout and one sample call")
        return cls(
            session_name=session_name,
            base_model=base_model,
            region=region,
            sample_calls=sample_calls,
            rollouts=rollouts,
            prompt_tokens=prompt_tokens,
            response_tokens=response_tokens,
            capped=capped,
            max_tokens=max_tokens,
            elapsed_s=elapsed_s,
            prices=prices,
        )

    @property
    def mean_prompt_tokens(self) -> float:
        """Mean prompt tokens per rollout."""
        return self.prompt_tokens / self.rollouts

    @property
    def mean_call_prompt_tokens(self) -> float:
        """Mean prompt tokens per sample call; every sequence a call returns trains on the whole prompt."""
        return self.prompt_tokens / self.sample_calls

    @property
    def mean_response_tokens(self) -> float:
        """Mean response tokens per rollout."""
        return self.response_tokens / self.rollouts

    def measured_usage(self, prices: Prices) -> UsageSnapshot:
        """The pilot's own spend from the tokens it sent and received; exact, unlike the lagging Describe."""
        tokens = {"prefill": self.prompt_tokens, "sample": self.response_tokens, "train": 0}
        usd = {d: tokens[d] * prices.per_token(d) for d in DIMS}
        return UsageSnapshot(
            session_name=self.session_name,
            status="",
            tokens=tokens,
            usd=usd,
            total_tokens=sum(tokens.values()),
            total_usd=sum(usd.values()),
            last_modified="",
            observed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            sequence_number=None,
            step=0,
        )

    def summary(self) -> str:
        """One-line summary of the pilot run."""
        return (
            f"pilot on {self.session_name}: {self.sample_calls} sample calls, {self.rollouts} rollouts, "
            f"{self.mean_prompt_tokens:.0f} prompt and {self.mean_response_tokens:.0f} response tokens a rollout "
            f"({self.capped} hit the {self.max_tokens}-token cap), no training step, {self.elapsed_s:.0f}s"
        )


def run_pilot(
    training_client: Any,
    dataset: Iterable[Any],
    *,
    pilot_samples: int,
    max_tokens: int,
    sequences_per_call: int = 1,
    sampling_params: dict | None = None,
    prompt_fn: Callable | None = None,
    sampling_client=None,
    model_package_arn: str = "",
    chat_template: bool = True,
    tokenizer=None,
    hub_client=None,
    hf_model_id: str | None = None,
    timeout: float = 1800,
    prices: Prices | None = None,
    describe_fn=None,
    service_client=None,
    sagemaker_client=None,
    **meter_kwargs,
) -> PilotRun:
    """Pilot: sample the first ``pilot_samples`` prompts of ``dataset`` on the session, then stop.

    One ``sample`` call per prompt, ``sequences_per_call`` sequences each, every response capped at ``max_tokens``
    (the same cap the real run will use). Nothing is trained, so the session is left where it was; call
    ``estimate_from_pilot`` on the result, then run the real loop on the same session when the figure fits.

    The pilot is only as good as its likeness to the real loop, so pass the loop's own pieces: ``prompt_fn`` (row ->
    prompt text or token ids, exactly as the loop renders a prompt for the sampler; the default applies the model's
    HF chat template to a single user turn, which is not what every loop does, and a different system prompt or
    reasoning setting changes how long the model answers), ``sampling_params`` (temperature and so on) and the call
    shape (prefill is billed once per ``sample`` call, so a loop that calls ``sample`` once per rollout is piloted
    with ``sequences_per_call=1``).

    Response tokens come from the returned sequences. When the session can be Described (``describe_fn``,
    ``service_client`` or ``sagemaker_client``), the service's BillableTokenUsage is read afterwards as a
    cross-check; it lags the calls by about a minute. Single-turn loops only: an agent loop makes several calls per
    rollout and is not reproduced here.
    """
    if pilot_samples < 1 or sequences_per_call < 1 or max_tokens < 1:
        raise ValueError("pilot_samples, sequences_per_call and max_tokens must be >= 1")
    base_model = getattr(training_client, "_base_model", None) or ""
    tok = (
        tokenizer if tokenizer is not None else _load_tokenizer(base_model, hub_client, hf_model_id)
    )
    params = {**DEFAULT_SAMPLING, **(sampling_params or {}), "max_tokens": max_tokens}
    sampler = (
        sampling_client
        if sampling_client is not None
        else training_client.create_sampling_client(model_package_arn)
    )
    start = time.time()
    futures, prompt_tokens = [], 0
    for row in dataset:
        if len(futures) >= pilot_samples:
            break
        if prompt_fn is not None:
            rendered = prompt_fn(row)
            ids = (
                list(rendered)
                if not isinstance(rendered, str)
                else tok.encode(rendered, add_special_tokens=False)
            )
        else:
            prompt, _ = _row_texts(row, tok, template_prompt=chat_template)
            ids = tok.encode(prompt, add_special_tokens=False)
        prompt_tokens += len(
            ids
        )  # the service bills a call's prompt once, however many sequences it returns
        futures.append(sampler.sample(ids, num_samples=sequences_per_call, sampling_params=params))
    if not futures:
        raise ValueError("the dataset has no rows")
    response_tokens = capped = rollouts = 0
    for f in futures:
        for seq in f.result(timeout=timeout).sequences:
            rollouts += 1
            response_tokens += len(seq.tokens)
            capped += str(getattr(seq.stop_reason, "value", seq.stop_reason)) == "length"
    elapsed = time.time() - start
    session_name = getattr(training_client, "training_session_name", "") or meter_kwargs.get(
        "session_name", ""
    )
    region = (
        meter_kwargs.pop("region", None) or getattr(service_client, "_region", None) or "us-west-2"
    )
    usage = None
    if describe_fn is not None or service_client is not None or sagemaker_client is not None:
        meter = SessionMeter(
            service_client,
            training_client,
            describe_fn=describe_fn,
            sagemaker_client=sagemaker_client,
            prices=prices,
            region=region,
            base_model=base_model or None,
            **meter_kwargs,
        )
        prices, usage = meter.prices, meter.read(step=0)
    return PilotRun(
        session_name=session_name,
        base_model=base_model,
        region=region,
        sample_calls=len(futures),
        rollouts=rollouts,
        prompt_tokens=prompt_tokens,
        response_tokens=response_tokens,
        capped=capped,
        max_tokens=max_tokens,
        elapsed_s=elapsed,
        usage=usage,
        prices=prices,
    )


__all__ = ["PilotRun", "run_pilot"]
