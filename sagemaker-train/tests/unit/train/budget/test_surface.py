"""One estimate call that takes the training config; dispatches on method and on what is known."""

import pytest

from sagemaker.train.budget.estimate import (
    CostEstimate,
    PilotEstimate,
    SftCostEstimate,
    MaxCost,
)
from sagemaker.train.budget.pilot import PilotRun
from sagemaker.train.budget.surface import Estimate, RunConfig, estimate_cost

ROWS = [{"question": " ".join(["w"] * 100), "answer": "a b c d"}]


class Args:
    """A cookbook argparse namespace."""

    base_model = "openai/gpt-oss-20b"
    base_model_arn = (
        "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
        "openai-reasoning-gpt-oss-20b/3.43.2"
    )
    dataset_path = "data/gsm8k_train.jsonl"
    batch_size, responses_per_prompt, max_steps, max_tokens, max_turns, epochs = (
        32,
        4,
        10,
        8192,
        1,
        1,
    )
    region = "us-west-2"


def test_run_config_from_cookbook_args_and_rft_job_config():
    c = RunConfig.from_args(Args(), dataset=ROWS)
    assert (
        c.base_model,
        c.method,
        c.prompts_per_step,
        c.rollouts_per_prompt,
        c.steps,
        c.max_tokens,
        c.max_turns,
    ) == (Args.base_model_arn, "rl", 32, 4, 10, 8192, 1)
    job = {
        "global_batch_size": 32,
        "group_size": 4,
        "max_steps": 5,
        "sampling_max_tokens": 2048,
        "max_turns": 30,
    }
    j = RunConfig.from_job_config("arn:model", job, dataset=ROWS)
    assert (j.prompts_per_step, j.rollouts_per_prompt, j.steps, j.max_tokens, j.max_turns) == (
        32,
        4,
        5,
        2048,
        30,
    )
    with pytest.raises(ValueError):
        RunConfig.from_job_config(
            "arn:model", {"group_size": 4}, dataset=ROWS
        )  # batch and steps missing


def test_sft_config_gives_the_exact_estimate(gpt_oss, fake_tokenizer):
    c = RunConfig(base_model="m", method="sft", dataset=ROWS, epochs=3)
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert isinstance(e, Estimate) and e.kind == "exact" and isinstance(e.detail, SftCostEstimate)
    assert e.low == e.high == e.max == pytest.approx(e.detail.usd["total"])
    assert e.summary() == f"Estimated ${e.low:.2f} at list price (SFT, 1 rows x 3 epochs)."


def test_rl_config_before_launch_gives_the_max_cost_only(gpt_oss, fake_tokenizer):
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=200,
    )
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.kind == "max" and isinstance(e.detail, MaxCost)
    assert e.low is None and e.high is None
    # 320 rollouts x (100 prompt + 200 response): prefill 32k, sample 64k, train 96k
    assert e.max == pytest.approx(0.032 * 0.12 + 0.064 * 0.30 + 0.096 * 0.36)
    assert e.summary() == (
        f"Max ${e.max:.2f} at list price if every response reaches max_tokens=200. For a more accurate "
        "range, run a pilot (TrainingClient.run_pilot, or --pilot_samples on a recipe)."
    )


def test_rl_job_config_before_launch_points_at_a_one_step_pilot_job(gpt_oss, fake_tokenizer):
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=200,
        billing="mtrl_job",
    )
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.summary() == (
        f"Max ${e.max:.2f} at list price if every response reaches max_tokens=200. For a more accurate "
        "range, start a pilot job with max_steps=1 and the smallest batch, then estimate from it."
    )


def test_rl_agent_config_takes_the_context_limit_from_the_tokenizer(gpt_oss, fake_tokenizer):
    fake_tokenizer.model_max_length = 32_000
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=2048,
        max_turns=30,
    )
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.detail.agent and e.detail.tokens["prefill"] == 30 * 32_000
    fake_tokenizer.model_max_length = int(1e30)  # HF's "unset" sentinel
    with pytest.raises(ValueError) as err:
        estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert str(err.value) == (
        "Your agent makes more than one model call per rollout (max_turns > 1), so we need the most tokens "
        "each call can hold. The tokenizer doesn't report this, so pass context_limit=N."
    )


def test_rl_config_with_a_pilot_gives_the_range(gpt_oss, fake_tokenizer):
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=2000,
    )
    p = PilotRun.from_tokens(
        session_name="s",
        base_model="m",
        region="us-west-2",
        prompt_tokens=400,
        response_tokens=4000,
        rollouts=8,
        sample_calls=8,
        max_tokens=2000,
    )
    e = estimate_cost(c, pilot=p, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.kind == "range" and isinstance(e.detail, PilotEstimate)
    assert e.low == pytest.approx(e.detail.expected.usd["total"]) and e.high == pytest.approx(
        e.detail.high.usd["total"]
    )
    assert e.max == pytest.approx(e.detail.bound.usd["total"])
    assert e.summary() == (
        f"Estimated ${e.low:.2f}-${e.high:.2f} at list price. Max ${e.max:.2f} at max_tokens=2000. "
        "This estimate uses response lengths from before training. Responses get longer or shorter as the "
        "model learns, so estimate again after about 5 training steps for a number to plan with."
    )  # a pilot trains nothing: says to estimate again
    assert "Step-0" not in e.summary()


def test_a_range_without_a_maximum_prints_only_the_range():
    from types import SimpleNamespace

    e = Estimate("range", 5.7, 8.55, None, SimpleNamespace(steps_measured=2), "m", max_tokens=1024)
    assert e.summary() == "Estimated $5.70-$8.55 at list price."


def test_fits_budget_uses_high_for_a_range_and_max_for_a_ceiling(gpt_oss, fake_tokenizer):
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=200,
    )
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer, max_budget_usd=1.0)
    assert e.fits_budget is True and "Fits the $1.00 budget" in e.summary()
    e = estimate_cost(c, prices=gpt_oss, tokenizer=fake_tokenizer, max_budget_usd=0.01)
    assert e.fits_budget is False and "Exceeds the $0.01 budget" in e.summary()
    p = PilotRun.from_tokens(
        session_name="s",
        base_model="m",
        region="us-west-2",
        prompt_tokens=800,
        response_tokens=400,
        rollouts=8,
        sample_calls=8,
        max_tokens=200,
    )
    e = estimate_cost(c, pilot=p, prices=gpt_oss, tokenizer=fake_tokenizer, max_budget_usd=0.05)
    assert (
        e.high < 0.05 < e.max and e.fits_budget is True
    )  # the range fits even though the ceiling does not
    assert e.fits_budget is True and e.summary().endswith("Fits the $0.05 budget (max does not).")


def test_old_token_dict_call_still_prices(gpt_oss):
    e = estimate_cost("m", {"prefill": 0, "sample": 0, "train": 1_000_000}, prices=gpt_oss)
    assert isinstance(e, CostEstimate) and e.usd["total"] == pytest.approx(0.36)


def test_pilot_path_never_loads_a_tokenizer(gpt_oss, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("tokenizer loaded on the pilot path")

    monkeypatch.setattr("sagemaker.train.budget.estimate._load_tokenizer", boom)
    c = RunConfig(
        base_model="arn:unknown",
        method="rl",
        dataset=[],
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=200,
    )
    p = PilotRun.from_tokens(
        session_name="s",
        base_model="arn:unknown",
        region="us-west-2",
        prompt_tokens=80,
        response_tokens=400,
        rollouts=8,
        sample_calls=8,
        max_tokens=200,
    )
    assert estimate_cost(c, pilot=p, prices=gpt_oss).kind == "range"


def test_a_pilot_with_several_sequences_per_call_trains_every_rollout_on_its_full_prompt(
    gpt_oss, fake_tokenizer
):
    # 4 sample calls of 2 sequences: each call bills its 100-token prompt once, each response is 50 tokens.
    c = RunConfig(
        base_model="m",
        method="rl",
        dataset=ROWS,
        prompts_per_step=8,
        rollouts_per_prompt=2,
        steps=10,
        max_tokens=2000,
    )
    p = PilotRun.from_tokens(
        session_name="s",
        base_model="m",
        region="us-west-2",
        prompt_tokens=400,
        response_tokens=400,
        rollouts=8,
        sample_calls=4,
        max_tokens=2000,
    )
    e = estimate_cost(c, pilot=p, prices=gpt_oss, tokenizer=fake_tokenizer)
    rollouts = 8 * 2 * 10
    assert e.detail.expected.tokens == {
        "prefill": rollouts * 50,
        "sample": rollouts * 50,
        "train": rollouts * (100 + 50),
    }
    assert e.detail.bound.tokens["train"] == rollouts * (100 + 2000)
