"""run_pilot: a sample-only pilot on the real session, then estimate_from_pilot on what it measured."""

import pytest

from sagemaker.train.budget.estimate import PilotEstimate, estimate_from_pilot
from sagemaker.train.budget.pilot import PilotRun, run_pilot
from tests.unit.train.budget.conftest import describe_response


class Seq:
    def __init__(self, n, stop="stop"):
        self.tokens, self.stop_reason = list(range(n)), stop


class Resp:
    def __init__(self, seqs):
        self.sequences = seqs


class Future:
    def __init__(self, value):
        self._v = value

    def result(self, timeout=None):
        return self._v


class FakeSampler:
    """Answers every call with the configured response lengths; records what it was asked."""

    def __init__(self, lengths, capped=0):
        self.lengths, self.capped, self.calls = lengths, capped, []

    def sample(self, prompt, num_samples=1, sampling_params=None):
        self.calls.append({"prompt": prompt, "num_samples": num_samples, "params": sampling_params})
        seqs = [
            Seq(self.lengths[i % len(self.lengths)], "length" if i < self.capped else "stop")
            for i in range(num_samples)
        ]
        return Future(Resp(seqs))


class FakeTC:
    training_session_name = "pilot-s"
    _base_model = (
        "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"
        "openai-reasoning-gpt-oss-20b/3.43.2"
    )
    current_sequence_number = 0

    def __init__(self, sampler):
        self._sampler, self.created = sampler, 0

    def create_sampling_client(self, model_package_arn=""):
        self.created += 1
        return self._sampler


def _rows(n, words=10):
    return [{"question": " ".join(["w"] * words), "answer": "x"} for _ in range(n)]


def test_run_pilot_samples_at_most_pilot_samples_and_measures_tokens(fake_tokenizer):
    sampler = FakeSampler([400, 600], capped=1)
    tc = FakeTC(sampler)
    p = run_pilot(
        tc,
        _rows(50),
        pilot_samples=3,
        sequences_per_call=2,
        max_tokens=1000,
        tokenizer=fake_tokenizer,
    )
    assert isinstance(p, PilotRun)
    assert tc.created == 1 and len(sampler.calls) == 3
    assert sampler.calls[0]["num_samples"] == 2 and sampler.calls[0]["params"]["max_tokens"] == 1000
    assert sampler.calls[0]["prompt"] == list(range(10))  # token ids, not text
    assert p.sample_calls == 3 and p.rollouts == 6
    assert p.prompt_tokens == 30 and p.response_tokens == 3 * (
        400 + 600
    )  # prompt billed once per call
    assert (
        p.mean_prompt_tokens == 5 and p.mean_response_tokens == 500
    )  # per rollout, as the loop pays it
    assert p.capped == 3 and p.max_tokens == 1000
    assert p.usage is None  # no service client: nothing read from Describe
    assert p.trained_steps == 0


def test_run_pilot_uses_a_given_sampler_and_reads_spend_from_describe(fake_tokenizer, gpt_oss):
    sampler = FakeSampler([100])
    tc = FakeTC(FakeSampler([999]))
    seen = []

    def describe(name):
        seen.append(name)
        return describe_response(prefill=1000, sample=500, train=0)

    p = run_pilot(
        tc,
        _rows(2),
        pilot_samples=5,
        max_tokens=512,
        sampling_client=sampler,
        tokenizer=fake_tokenizer,
        describe_fn=describe,
        prices=gpt_oss,
    )
    assert tc.created == 0 and len(sampler.calls) == 2  # dataset shorter than the limit
    assert seen == ["pilot-s"]
    assert p.usage.tokens == {"prefill": 1000, "sample": 500, "train": 0}
    assert p.usage.total_usd == pytest.approx(0.001 * 0.12 + 0.0005 * 0.30)


@pytest.mark.parametrize(
    "kw", [{"pilot_samples": 0}, {"sequences_per_call": 0}, {"max_tokens": 0}, {"dataset": []}]
)
def test_run_pilot_rejects_bad_inputs(kw, fake_tokenizer):
    args = dict(dataset=_rows(3), pilot_samples=2, max_tokens=512, tokenizer=fake_tokenizer)
    args.update(kw)
    with pytest.raises(ValueError):
        run_pilot(FakeTC(FakeSampler([10])), **args)


def test_estimate_from_pilot_projects_a_sample_only_pilot_run(fake_tokenizer, gpt_oss):
    # 4 prompts x 2 rollouts: 100 prompt tokens, 500 response tokens each; planned 10 steps of 8 x 4 rollouts
    p = run_pilot(
        FakeTC(FakeSampler([500])),
        _rows(4, words=100),
        pilot_samples=4,
        sequences_per_call=2,
        max_tokens=2000,
        tokenizer=fake_tokenizer,
    )
    e = estimate_from_pilot(
        p, planned_steps=10, prompts_per_step=8, rollouts_per_prompt=4, prices=gpt_oss
    )
    assert isinstance(e, PilotEstimate)
    n = 8 * 4 * 10
    # prefill is billed once per call (two rollouts share a 100-token prompt: 50 a rollout);
    # each rollout trains on its whole 100-token prompt plus its response, derived since the pilot trained nothing
    assert e.expected.tokens == {"prefill": n * 50, "sample": n * 500, "train": n * 600}
    assert e.high.usd["total"] == pytest.approx(1.5 * e.expected.usd["total"])
    assert e.bound.tokens == {"prefill": n * 50, "sample": n * 2000, "train": n * 2100}
    assert e.steps_measured == 0 and e.rollouts_measured == 8 and e.measured_response_tokens == 500
    assert e.spent.tokens == {"prefill": 400, "sample": 4000, "train": 0}  # measured from the calls
    assert e.spent.total_usd == pytest.approx(0.0004 * 0.12 + 0.004 * 0.30)
    s = e.summary()
    assert "10 steps (based on 8 sampled rollouts, no training step)" in s
    assert "Max        $" in s and "Spent so far" in s
    assert (
        "  This estimate uses response lengths from before training. Responses get longer or shorter as the "
        "model learns, so estimate again after about 5 training steps for a number to plan with."
    ) in s.splitlines()
    assert "Step-0" not in s
    assert any("derived" in a.lower() and "train" in a.lower() for a in e.assumptions)
    assert any("step 5" in a for a in e.assumptions)


def test_estimate_from_pilot_run_spends_measured_tokens_and_keeps_describe_as_a_cross_check(
    fake_tokenizer, gpt_oss
):
    p = run_pilot(
        FakeTC(FakeSampler([50])),
        _rows(1),
        pilot_samples=1,
        max_tokens=512,
        tokenizer=fake_tokenizer,
        describe_fn=lambda n: describe_response(prefill=3, sample=20, train=0),
        prices=gpt_oss,
    )
    e = estimate_from_pilot(
        p, planned_steps=2, prompts_per_step=1, rollouts_per_prompt=1, prices=gpt_oss
    )
    assert e.spent.tokens == {
        "prefill": 10,
        "sample": 50,
        "train": 0,
    }  # what the calls sent and received
    assert p.usage.tokens["sample"] == 20  # the lagging service counter, kept
    assert e.expected.tokens == {"prefill": 20, "sample": 100, "train": 120}


def test_estimate_from_pilot_run_needs_the_loop_shape(fake_tokenizer, gpt_oss):
    p = run_pilot(
        FakeTC(FakeSampler([50])),
        _rows(1),
        pilot_samples=1,
        max_tokens=512,
        tokenizer=fake_tokenizer,
    )
    with pytest.raises(ValueError):
        estimate_from_pilot(p, planned_steps=2, prices=gpt_oss)


def test_run_pilot_uses_the_loops_own_prompt_renderer(fake_tokenizer):
    sampler = FakeSampler([10])
    seen = []

    def render(row):  # the loop's template: a system frame around the question, as text
        seen.append(row)
        return "sys a b " + row["question"]

    p = run_pilot(
        FakeTC(sampler),
        _rows(2, words=3),
        pilot_samples=2,
        max_tokens=64,
        prompt_fn=render,
        tokenizer=fake_tokenizer,
    )
    assert (
        len(seen) == 2 and p.prompt_tokens == 2 * 6
    )  # "sys a b" + 3 words, encoded by the tokenizer
    p = run_pilot(
        FakeTC(sampler),
        _rows(1),
        pilot_samples=1,
        max_tokens=64,
        prompt_fn=lambda r: [7, 8, 9],
        tokenizer=fake_tokenizer,
    )
    assert p.prompt_tokens == 3 and sampler.calls[-1]["prompt"] == [
        7,
        8,
        9,
    ]  # token ids pass straight through
