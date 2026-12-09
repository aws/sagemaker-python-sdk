import pytest

from sagemaker.train.budget.estimate import (
    NOT_A_GUARANTEE,
    NOT_INCLUDED,
    PilotEstimate,
    MaxCost,
    estimate_cost,
    estimate_from_pilot,
    estimate_sft_cost,
    estimate_max_cost,
)
from tests.unit.train.budget.conftest import describe_response


def _prompts(n_tokens_each):
    return [{"prompt": " ".join(["w"] * n), "completion": "x"} for n in n_tokens_each]


def test_estimate_tokens_is_a_ceiling_at_the_response_cap(fake_tokenizer):
    # two prompts of 80 and 120 whitespace tokens: mean prompt length 100; every response at the 200-token cap
    e = estimate_max_cost(
        "m",
        _prompts([80, 120]),
        prompts_per_step=8,
        rollouts_per_prompt=4,
        steps=10,
        max_tokens=200,
        tokenizer=fake_tokenizer,
    )
    assert isinstance(e, MaxCost)
    assert e.rows == 2 and e.mean_prompt_tokens == 100
    assert e.tokens == {"prefill": 32_000, "sample": 64_000, "train": 96_000, "total": 192_000}
    assert e.per_response_token == {"sample": 32, "train": 32}
    assert not hasattr(e, "expected") and not hasattr(e, "bound") and not hasattr(e, "high")
    assert not e.agent
    assert any("most the run can bill" in a and "pilot" in a for a in e.assumptions)
    assert not any("avg_response_tokens" in a for a in e.assumptions)


def test_estimate_tokens_known_share_is_the_prompt_part_of_the_ceiling(fake_tokenizer):
    # 100 prompt tokens, 200-token cap: prompt tokens are 1/3 of prefill+sample and of train, so of the total.
    e = estimate_max_cost(
        "m",
        _prompts([100]),
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=200,
        tokenizer=fake_tokenizer,
    )
    assert e.known_share == pytest.approx(1 / 3)


def test_estimate_tokens_agent_ceiling_uses_call_and_context_limits_only(fake_tokenizer):
    # OfficeBench-shaped loop capped at 30 calls a rollout on a 32k context: every call reads a full context and
    # answers at the cap, and the merged training sequence cannot exceed the context either. No priors.
    e = estimate_max_cost(
        "m",
        _prompts([200]),
        prompts_per_step=32,
        rollouts_per_prompt=4,
        steps=5,
        max_tokens=2048,
        max_calls_per_rollout=30,
        context_limit=32_000,
        tokenizer=fake_tokenizer,
    )
    n = 32 * 4 * 5
    assert e.agent and e.mean_prompt_tokens == 200
    assert e.tokens == {
        "prefill": n * 30 * 32_000,
        "sample": n * 30 * 2048,
        "train": n * 32_000,
        "total": n * (30 * 34_048 + 32_000),
    }
    assert e.known_share == 0.0
    assert e.per_response_token == {"sample": 32 * 4 * 30, "train": 0}
    assert any("context_limit" in a for a in e.assumptions)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_calls_per_rollout": 0, "context_limit": 100},
        {"max_calls_per_rollout": 5},  # a call limit without context_limit cannot give a ceiling
        {"context_limit": 100},  # and the reverse
        {"max_calls_per_rollout": 5, "context_limit": 0},
    ],
)
def test_estimate_tokens_agent_ceiling_rejects_bad_inputs(kw, fake_tokenizer):
    args = dict(
        dataset=_prompts([10]),
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=100,
        tokenizer=fake_tokenizer,
    )
    args.update(kw)
    with pytest.raises(ValueError):
        estimate_max_cost("m", **args)


class TemplateTokenizer:
    """Whitespace tokenizer whose chat template adds three words around a single user turn."""

    chat_template = "{{ messages }}"

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        return "<user> " + " ".join(m["content"] for m in messages) + " </user> <assistant>"


def test_estimate_tokens_applies_chat_template_to_plain_prompt_rows():
    rows = [{"prompt": "a b c d"}, {"question": "a b c d"}]
    e = estimate_max_cost(
        "m",
        rows,
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=10,
        tokenizer=TemplateTokenizer(),
    )
    assert e.mean_prompt_tokens == 7
    e = estimate_max_cost(
        "m",
        rows,
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=10,
        tokenizer=TemplateTokenizer(),
        chat_template=False,
    )
    assert e.mean_prompt_tokens == 4
    assert any("chat template" in a for a in e.assumptions)


def test_estimate_sft_cost_does_not_template_plain_prompt_rows(gpt_oss):
    e = estimate_sft_cost(
        "m",
        [{"prompt": "a b c d", "completion": "e"}],
        prices=gpt_oss,
        tokenizer=TemplateTokenizer(),
    )
    assert e.prompt_tokens == 4


class PilotSvc:
    _region = "us-west-2"

    def __init__(self, resp):
        self._sagemaker_client, self.resp, self.calls = self, resp, []

    def describe_training_session(self, TrainingSessionName):
        return self.resp

    def describe_job(self, JobName, JobCategory):
        self.calls.append((JobName, JobCategory))
        return self.resp


class PilotTC:
    training_session_name = "pilot"
    _base_model = (
        "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
        "openai-reasoning-gpt-oss-20b/3.43.2"
    )
    current_sequence_number = 4


def test_estimate_from_pilot_projects_measured_steps_with_margin_and_bound(gpt_oss):
    # 2 pilot steps at 8 rollouts a step billed 200k prefill, 8k sample (500 tokens a response), 208k train;
    # planned 100 steps, response cap 10,000.
    svc = PilotSvc(describe_response(200_000, 8_000, 208_000))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=100,
        steps_done=2,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=10_000,
        rollouts_per_step=8,
    )
    assert isinstance(e, PilotEstimate)
    assert e.steps_measured == 2 and e.planned_steps == 100 and e.margin == 1.5
    assert e.expected.tokens == {"prefill": 10_000_000, "sample": 400_000, "train": 10_400_000}
    assert e.expected.usd["total"] == pytest.approx(1.2 + 0.12 + 3.744)
    assert e.high.usd["total"] == pytest.approx(1.5 * e.expected.usd["total"])
    # ceiling keeps the measured prefill and puts every response at the cap: 8 x 100 x 10,000 sample tokens
    assert e.bound.tokens == {"prefill": 10_000_000, "sample": 8_000_000, "train": 18_000_000}
    assert e.spent.total_usd == pytest.approx(0.2 * 0.12 + 0.008 * 0.30 + 0.208 * 0.36)
    assert e.measured_response_tokens == 500
    s = e.summary()
    assert "100 steps (based on 2 measured steps)" in s
    assert "Expected   $5.06   High $7.60 (1.5x margin)" in s
    assert "Spent so far $0.1013" in s
    assert "  Max        $10.08 if every response reaches max_tokens" in s
    assert "hits max_tokens" not in s
    lines = s.splitlines()
    assert lines[-2] == f"  {NOT_INCLUDED}" and lines[-1] == f"  {NOT_A_GUARANTEE}"
    assert NOT_A_GUARANTEE == (
        "Your bill can be higher or lower than the estimate, mostly because response lengths change as the "
        "model trains. An estimate is not a guarantee."
    )
    assert "before training" not in s  # measured on real steps: no step-0 caveat
    assert e.label == "at list price"


def test_estimate_from_pilot_without_cap_has_no_bound_and_takes_steps_from_sequence(gpt_oss):
    svc = PilotSvc(describe_response(100, 100, 200))
    e = estimate_from_pilot(
        PilotTC(), planned_steps=10, service_client=svc, prices=gpt_oss, margin=2.0
    )
    assert e.steps_measured == 2 and e.bound is None and e.measured_response_tokens is None
    assert e.high.usd["total"] == pytest.approx(2 * e.expected.usd["total"])
    assert "Ceiling" not in e.summary()
    with pytest.raises(ValueError):
        estimate_from_pilot(
            PilotTC(),
            planned_steps=10,
            steps_done=2,
            service_client=svc,
            prices=gpt_oss,
            margin=0.9,
        )
    with pytest.raises(ValueError):  # a cap without the loop shape cannot give a bound
        estimate_from_pilot(
            PilotTC(),
            planned_steps=10,
            steps_done=2,
            service_client=svc,
            prices=gpt_oss,
            max_tokens=100,
        )


def test_estimate_from_pilot_high_never_exceeds_the_ceiling(gpt_oss):
    # responses already near the cap: 950 of 1000 tokens, so 1.5x expected would pass the ceiling
    svc = PilotSvc(describe_response(1_000, 15_200, 16_200))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=10,
        steps_done=2,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=1000,
        rollouts_per_step=8,
    )
    assert e.measured_response_tokens == 950
    assert e.high == e.bound


def test_estimate_from_pilot_projects_from_the_steps_the_sample_tokens_prove(gpt_oss):
    # Read 90 s after step 1 at 8 rollouts and a 1000-token cap: the sweep already folded in part of step 2, so
    # 12,000 sample tokens are billed. One step cannot bill more than 8,000, so at least 2 steps are reflected
    # and the projection divides by 2, not by the caller's steps_done=1.
    svc = PilotSvc(describe_response(2_000, 12_000, 14_000))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=10,
        steps_done=1,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=1000,
        rollouts_per_step=8,
    )
    assert e.steps_measured == 2
    assert e.steps_source == "caller; billed sample tokens cover at least 2 steps"
    assert e.expected.tokens == {"prefill": 10_000, "sample": 60_000, "train": 70_000}
    assert e.bound.tokens["sample"] == 80_000
    assert e.expected.usd["total"] <= e.high.usd["total"] <= e.bound.usd["total"]
    assert e.measured_response_tokens == 750
    assert "based on 2 measured steps" in e.summary()


def test_estimate_from_pilot_keeps_the_callers_steps_when_the_sample_tokens_fit(gpt_oss):
    svc = PilotSvc(describe_response(2_000, 8_000, 10_000))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=10,
        steps_done=1,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=1000,
        rollouts_per_step=8,
    )
    assert e.steps_measured == 1 and e.steps_source == "caller"


def test_estimate_from_pilot_counts_every_agent_call_before_proving_steps(gpt_oss):
    # an agent making up to 3 calls a rollout can bill 24,000 sample tokens in one step
    svc = PilotSvc(describe_response(2_000, 12_000, 14_000))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=10,
        steps_done=1,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=1000,
        rollouts_per_step=8,
        calls_per_rollout=3,
    )
    assert e.steps_measured == 1 and e.steps_source == "caller"


def test_estimate_from_pilot_drops_a_maximum_the_usage_already_passes(gpt_oss):
    # 2 steps x 8 rollouts at a 1000-token cap is 16,000 sample tokens if each rollout makes one call; 40,000
    # billed means several calls per rollout (an agent) or more steps than steps_done. With 4 planned steps the
    # whole run caps at 32,000, so no step count explains the usage. Found live on 11-23: the range printed
    # "Estimated $5.70-$3.21" because high was clipped to a maximum below expected.
    svc = PilotSvc(describe_response(1_000, 40_000, 41_000))
    e = estimate_from_pilot(
        PilotTC(),
        planned_steps=4,
        steps_done=2,
        service_client=svc,
        prices=gpt_oss,
        max_tokens=1000,
        rollouts_per_step=8,
    )
    assert e.steps_measured == 2 and e.bound is None
    assert e.high.usd["total"] == pytest.approx(1.5 * e.expected.usd["total"])
    assert e.expected.usd["total"] <= e.high.usd["total"]
    assert "Max " not in e.summary()


def test_estimate_from_pilot_rejects_an_empty_pilot(gpt_oss):
    svc = PilotSvc(describe_response(0, 0, 0))
    with pytest.raises(ValueError):
        estimate_from_pilot(
            PilotTC(), planned_steps=10, steps_done=2, service_client=svc, prices=gpt_oss
        )


def test_estimate_from_pilot_reads_a_job_through_describe_job(gpt_oss):
    from tests.unit.train.budget.conftest import describe_job_response

    svc = PilotSvc(describe_job_response(200_000, 8_000, 208_000, current_step=2))
    e = estimate_from_pilot(
        "ob-qwen",
        planned_steps=100,
        service_client=svc,
        prices=gpt_oss,
        job_category="AgentRFT",
        base_model="m",
    )
    assert svc.calls == [("ob-qwen", "AgentRFT")]
    assert (
        e.steps_measured == 2
        and e.spent.session_name == "ob-qwen"
        and e.spent.status == "InProgress"
    )
    assert e.expected.tokens == {"prefill": 10_000_000, "sample": 400_000, "train": 10_400_000}
    with pytest.raises(ValueError):  # no step finished yet
        estimate_from_pilot(
            "ob-qwen",
            planned_steps=100,
            service_client=PilotSvc(describe_job_response(0, 0, 0)),
            prices=gpt_oss,
            job_category="AgentRFT",
            base_model="m",
        )


def test_estimate_tokens_accepts_question_answer_and_prompt_only_rows(fake_tokenizer):
    # Cookbook RL datasets are {"question", "answer"}; a prompt-only row is enough for a token estimate.
    rows = [
        {"question": "a b c d"},
        {"question": "a b", "answer": "ignored for sampling"},
        {"prompt": "a b c"},
    ]
    e = estimate_max_cost(
        "m",
        rows,
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=10,
        tokenizer=fake_tokenizer,
    )
    assert e.rows == 3 and e.mean_prompt_tokens == 3


def test_estimate_sft_cost_question_answer_rows_count_answer_as_completion(gpt_oss, fake_tokenizer):
    e = estimate_sft_cost(
        "m", [{"question": "a b", "answer": "c d e"}], prices=gpt_oss, tokenizer=fake_tokenizer
    )
    assert e.prompt_tokens == 2 and e.completion_tokens == 3
    with pytest.raises(ValueError):  # SFT needs a completion to train on
        estimate_sft_cost("m", [{"question": "a b"}], prices=gpt_oss, tokenizer=fake_tokenizer)


def test_estimate_tokens_accepts_messages_rows_and_resolves_tokenizer_like_sdk(
    fake_tokenizer, monkeypatch
):
    seen = {}

    def fake_load(base_model, hub_client, hf_model_id=None):
        seen.update(base_model=base_model, hub_client=hub_client)
        return fake_tokenizer

    monkeypatch.setattr("sagemaker.train.budget.estimate._load_tokenizer", fake_load)
    rows = [
        {"messages": [{"role": "user", "content": "a b c"}, {"role": "assistant", "content": "d"}]}
    ]
    e = estimate_max_cost(
        "arn:x/Model/m/1",
        rows,
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=1,
        hub_client="HUB",
    )
    assert (
        seen == {"base_model": "arn:x/Model/m/1", "hub_client": "HUB"} and e.mean_prompt_tokens == 3
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"prompts_per_step": 0},
        {"rollouts_per_prompt": 0},
        {"steps": 0},
        {"dataset": []},
        {"max_tokens": 0},
    ],
)
def test_estimate_tokens_rejects_bad_inputs(kw, fake_tokenizer):
    args = dict(
        dataset=_prompts([10]),
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=5,
        tokenizer=fake_tokenizer,
    )
    args.update(kw)
    with pytest.raises(ValueError):
        estimate_max_cost("m", **args)


def test_estimate_cost_prices_token_estimate_at_list(gpt_oss, fake_tokenizer):
    t = estimate_max_cost(
        "m",
        _prompts([100]),
        prompts_per_step=10,
        rollouts_per_prompt=10,
        steps=100,
        max_tokens=200,
        tokenizer=fake_tokenizer,
    )
    e = estimate_cost("openai-reasoning-gpt-oss-20b", t, region="us-west-2", prices=gpt_oss)
    assert e.tokens == {"prefill": 1_000_000, "sample": 2_000_000, "train": 3_000_000}
    assert e.usd == {
        "prefill": pytest.approx(0.12),
        "sample": pytest.approx(0.60),
        "train": pytest.approx(1.08),
        "total": pytest.approx(1.80),
    }
    assert e.label == "at list price"
    assert e.prices == gpt_oss and e.region == "us-west-2"
    assert "Not included" in e.not_included
    assert not hasattr(e, "high") and not hasattr(e, "ceiling")
    assert "$1.80 at list price" in e.summary()


def test_estimate_cost_accepts_token_dict(gpt_oss, fake_tokenizer):
    t = estimate_max_cost(
        "m",
        [{"prompt": "", "completion": "x"}],
        prompts_per_step=1,
        rollouts_per_prompt=1,
        steps=1,
        max_tokens=1_000_000,
        tokenizer=fake_tokenizer,
    )
    e = estimate_cost("m", t.tokens, prices=gpt_oss)
    assert e.usd["total"] == pytest.approx(0.30 + 0.36)


def test_estimate_cost_rejects_negative(gpt_oss):
    with pytest.raises(ValueError):
        estimate_cost("m", {"prefill": -1, "sample": 0, "train": 0}, prices=gpt_oss)


def test_estimate_sft_cost_prompt_completion_rows(gpt_oss, fake_tokenizer):
    rows = [{"prompt": "a b c", "completion": "d e"}, {"prompt": "f", "completion": "g h i j"}]
    e = estimate_sft_cost("m", rows, epochs=3, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.rows == 2 and e.prompt_tokens == 4 and e.completion_tokens == 6
    assert e.tokens_per_epoch == 10
    assert e.tokens == {"prefill": 12, "sample": 0, "train": 30}
    assert e.usd["total"] == pytest.approx(12 * 0.12e-6 + 30 * 0.36e-6)
    assert e.label == "at list price"
    assert any("packing" in a.lower() for a in e.assumptions)


def test_estimate_sft_cost_messages_rows(gpt_oss, fake_tokenizer):
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hi there"},
                {"role": "assistant", "content": "hello you two"},
            ]
        }
    ]
    e = estimate_sft_cost("m", rows, epochs=1, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.prompt_tokens == 2 and e.completion_tokens == 3


def test_estimate_sft_cost_accepts_iterable_and_rejects_bad_row(gpt_oss, fake_tokenizer):
    e = estimate_sft_cost(
        "m", iter([{"prompt": "x", "completion": "y"}]), prices=gpt_oss, tokenizer=fake_tokenizer
    )
    assert e.rows == 1
    with pytest.raises(ValueError):
        estimate_sft_cost("m", [{"text": "x"}], prices=gpt_oss, tokenizer=fake_tokenizer)
    with pytest.raises(ValueError):
        estimate_sft_cost("m", [], prices=gpt_oss, tokenizer=fake_tokenizer)


def test_estimate_sft_cost_resolves_tokenizer_like_sdk(gpt_oss, fake_tokenizer, monkeypatch):
    seen = {}

    def fake_load(base_model, hub_client, hf_model_id=None):
        seen.update(base_model=base_model, hub_client=hub_client, hf_model_id=hf_model_id)
        return fake_tokenizer

    monkeypatch.setattr("sagemaker.train.budget.estimate._load_tokenizer", fake_load)
    e = estimate_sft_cost(
        "arn:x/Model/m/1", [{"prompt": "a", "completion": "b"}], prices=gpt_oss, hub_client="HUB"
    )
    assert seen == {"base_model": "arn:x/Model/m/1", "hub_client": "HUB", "hf_model_id": None}
    assert e.tokenizer_name == "FakeTokenizer"
