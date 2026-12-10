"""estimate_cost on the objects customers already hold: PySDK trainers, TrainingClient and ServiceClient."""

import io
import json

import pytest

from sagemaker.train.budget import trainer as bt
from sagemaker.train.budget import session as bs
from sagemaker.train.budget.exceptions import PricingUnavailableError
from sagemaker.train.budget.pilot import PilotRun
from sagemaker.train.budget.pricing import PriceCache, get_prices, usage_type
from sagemaker.train.common import TrainingType
from sagemaker.train.dpo_trainer import DPOTrainer
from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
from sagemaker.train.rlvr_trainer import RLVRTrainer
from sagemaker.train.sft_trainer import SFTTrainer
from sagemaker.train.training_session.service_client import ServiceClient
from sagemaker.train.training_session.training_client import TrainingClient
from tests.unit.train.budget.conftest import (
    FakePricing,
    describe_job_response,
    describe_response,
)

ROWS = [{"prompt": " ".join(["w"] * 100), "completion": "a b c d"}]
MODEL = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/m/1.0.0"


class FakeHP:
    """FineTuningOptions stand-in: the hub publishes every knob as a string."""

    def __init__(self, **kw):
        self._d = {k: str(v) for k, v in kw.items()}

    def to_dict(self):
        return dict(self._d)


class FakeSageMaker:
    def __init__(self, job=None, session=None):
        self.job, self.session, self.calls = job, session, []

    def describe_job(self, JobName, JobCategory):
        self.calls.append(("job", JobName, JobCategory))
        return self.job

    def describe_training_session(self, TrainingSessionName):
        self.calls.append(("session", TrainingSessionName))
        return self.session


class FakeBotoSession:
    region_name = "us-west-2"

    def __init__(self, s3=None):
        self._s3 = s3

    def client(self, name, **kw):
        assert name == "s3"
        return self._s3


class FakeSMSession:
    boto_region_name = "us-west-2"

    def __init__(self, sagemaker_client=None, s3=None):
        self.sagemaker_client = sagemaker_client
        self.boto_session = FakeBotoSession(s3)


def _trainer(cls, hp, dataset=ROWS, session=None, latest_job=None):
    t = object.__new__(cls)  # skip the hub lookups the real constructors make
    t.hyperparameters = FakeHP(**hp)
    t._model_arn = MODEL
    t._model_name = "m"
    t.training_dataset = dataset
    t.sagemaker_session = session
    t._latest_job = latest_job
    return t


MTRL_HP = dict(global_batch_size=8, group_size=4, max_steps=10, sampling_max_tokens=200)


# --- pricing: jobs and sessions bill under different usage types ---------------------------------


def test_usage_type_names_the_session_and_the_mtrl_job_sku():
    assert usage_type("us-west-2", "Prefill", "m") == "USW2-MultiTurnRFT:Session-LORA-Prefill-m"
    assert (
        usage_type("us-west-2", "Train", "m", kind="mtrl_job")
        == "USW2-MultiTurnRFT:Finetuning-LORA-Train-m"
    )
    with pytest.raises(ValueError, match="no Price List usage type"):
        usage_type("us-west-2", "Train", "m", kind="sft_job")


def test_get_prices_looks_up_the_job_sku_and_caches_it_apart_from_the_session_sku():
    fake = FakePricing(
        {
            "USW2-MultiTurnRFT:Finetuning-LORA-Prefill-m": 1.0,
            "USW2-MultiTurnRFT:Finetuning-LORA-Sample-m": 2.0,
            "USW2-MultiTurnRFT:Finetuning-LORA-Train-m": 3.0,
        }
    )
    p = get_prices("m", pricing_client=fake, kind="mtrl_job", cache=PriceCache())
    assert (p.prefill, p.sample, p.train) == (1.0, 2.0, 3.0)
    with pytest.raises(PricingUnavailableError):
        get_prices("m", pricing_client=fake, cache=PriceCache())  # session SKU not in the fake


def test_your_own_prices_are_used_instead_of_the_list_price_for_every_kind():
    for kind in ("session", "mtrl_job", "sft_job_lora", "sft_job_fullrank"):
        p = get_prices("m", kind=kind, price_per_1m={"prefill": 1, "sample": 2, "train": 3})
        assert (p.prefill, p.sample, p.train) == (1, 2, 3)


# --- trainer.estimate_cost() ---------------------------------------------------------------------


def test_mtrl_trainer_before_launch_gives_the_max_from_its_own_hyperparameters(
    gpt_oss, fake_tokenizer
):
    t = _trainer(MultiTurnRLTrainer, MTRL_HP)
    e = t.estimate_cost(max_turns=1, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.kind == "max"
    # 8 x 4 x 10 = 320 rollouts x (100 prompt + 200 response): prefill 32k, sample 64k, train 96k
    assert e.max == pytest.approx(0.032 * 0.12 + 0.064 * 0.30 + 0.096 * 0.36)
    assert "pilot_samples" not in e.summary()
    assert "max_steps=1" in e.summary()  # a job pilot is a one-step job


def test_mtrl_trainer_needs_max_turns_because_the_job_config_does_not_record_it(
    gpt_oss, fake_tokenizer
):
    t = _trainer(MultiTurnRLTrainer, MTRL_HP)
    with pytest.raises(ValueError) as err:
        t.estimate_cost(prices=gpt_oss, tokenizer=fake_tokenizer)
    assert str(err.value) == (
        "To estimate an agent run, we need the most model calls your agent makes in one rollout. Pass "
        "max_turns=N, or 1 if your agent makes a single call. The job configuration doesn't include this "
        "number, so we can't read it for you."
    )


def test_mtrl_trainer_after_launch_gives_the_range_from_the_jobs_billed_usage(gpt_oss):
    sm = FakeSageMaker(job=describe_job_response(4_000, 40_000, 44_000, current_step=2))
    job = type("Job", (), {"job_name": "ob-qwen"})()
    t = _trainer(MultiTurnRLTrainer, MTRL_HP, session=FakeSMSession(sm), latest_job=job)
    e = t.estimate_cost(prices=gpt_oss)
    assert e.kind == "range"
    assert sm.calls[0] == ("job", "ob-qwen", "AgentRFT")
    # 2 of 10 steps done: expected = 5x the billed tokens
    assert e.low == pytest.approx(5 * (0.004 * 0.12 + 0.040 * 0.30 + 0.044 * 0.36))


def test_mtrl_job_estimate_prices_with_the_job_sku(fake_tokenizer):
    fake = FakePricing(
        {f"USW2-MultiTurnRFT:Finetuning-LORA-{d}-m": 1.0 for d in ("Prefill", "Sample", "Train")}
    )
    t = _trainer(MultiTurnRLTrainer, MTRL_HP)
    e = t.estimate_cost(max_turns=1, pricing_client=fake, tokenizer=fake_tokenizer)
    assert e.max == pytest.approx((32_000 + 64_000 + 96_000) / 1e6)


def test_mtrl_job_range_also_prices_with_the_job_sku():
    fake = FakePricing(
        {f"USW2-MultiTurnRFT:Finetuning-LORA-{d}-m2": 1.0 for d in ("Prefill", "Sample", "Train")}
    )
    sm = FakeSageMaker(job=describe_job_response(1_000, 1_000, 2_000, current_step=1))
    job = type("Job", (), {"job_name": "j"})()
    t = _trainer(MultiTurnRLTrainer, MTRL_HP, session=FakeSMSession(sm), latest_job=job)
    t._model_arn = MODEL.replace("/m/", "/m2/")
    e = t.estimate_cost(pricing_client=fake)
    assert e.low == pytest.approx(
        10 * 4_000 / 1e6
    )  # session SKU absent from the fake, so this proves the job SKU


def test_sft_trainer_gives_the_exact_cost_when_prices_are_passed(gpt_oss, fake_tokenizer):
    t = _trainer(SFTTrainer, {"max_epochs": 3})
    e = t.estimate_cost(prices=gpt_oss, tokenizer=fake_tokenizer)
    assert e.kind == "exact" and e.detail.epochs == 3 and e.detail.rows == 1


def test_sft_trainer_prices_the_train_tokens_at_the_sft_job_rate_for_its_peft_setting(
    fake_tokenizer,
):
    # verified 11-23 in us-west-2: gpt-oss-20b LORA 3.00 / FULLRANK 4.50 USD per 1M tokens, one rate per SKU
    fake = FakePricing(
        {
            "USW2-ServerlessTraining:FineTuning-SFT-LORA-m": 3.00,
            "USW2-ServerlessTraining:FineTuning-SFT-FULLRANK-m": 4.50,
        }
    )
    t = _trainer(SFTTrainer, {"max_epochs": 2})  # training_type unset: LORA is the default
    e = t.estimate_cost(pricing_client=fake, tokenizer=fake_tokenizer)
    # 104 tokens a row x 1 row x 2 epochs = 208 train tokens at $3.00 per 1M; prefill and sample at 0
    assert e.kind == "exact" and e.detail.prices.train == 3.00
    assert (e.detail.prices.prefill, e.detail.prices.sample) == (0.0, 0.0)
    assert e.low == pytest.approx(208 * 3.00 / 1e6)
    assert e.detail.usd["prefill"] == 0.0
    assert fake.calls == ["USW2-ServerlessTraining:FineTuning-SFT-LORA-m"]
    t.training_type = TrainingType.FULL
    e = t.estimate_cost(pricing_client=fake, tokenizer=fake_tokenizer)
    assert e.detail.prices.train == 4.50 and e.low == pytest.approx(208 * 4.50 / 1e6)
    t.training_type = "LORA"  # the trainer also accepts the plain string
    e = t.estimate_cost(pricing_client=fake, tokenizer=fake_tokenizer)
    assert e.detail.prices.train == 3.00


def test_sft_trainer_in_a_region_without_sft_job_prices_says_so(fake_tokenizer):
    t = _trainer(SFTTrainer, {"max_epochs": 1}, session=FakeSMSession())
    t.sagemaker_session.boto_region_name = "ap-south-1"
    with pytest.raises(PricingUnavailableError) as err:
        t.estimate_cost(pricing_client=FakePricing({}), tokenizer=fake_tokenizer)
    assert str(err.value).startswith(
        "SFT jobs have list prices in ap-northeast-1, eu-west-1, us-east-1 and us-west-2, not ap-south-1. "
    )


def test_sft_assumptions_describe_the_job_sku():
    from sagemaker.train.budget.estimate import SFT_ASSUMPTIONS

    joined = " ".join(SFT_ASSUMPTIONS)
    assert "one per-token rate" in joined and "every token processed" in joined
    assert "open question" not in joined


def test_rlvr_trainer_is_billed_per_hour_so_estimate_cost_does_not_cover_it(gpt_oss):
    t = _trainer(RLVRTrainer, {"global_batch_size": 8, "max_steps": 10, "max_new_tokens": 200})
    with pytest.raises(NotImplementedError) as err:
        t.estimate_cost(prices=gpt_oss)
    assert str(err.value) == (
        "RLVR jobs are billed per hour of training, not per token, so estimate_cost doesn't cover them."
    )


def test_rl_trainer_with_an_unrecognised_knob_names_what_it_found(gpt_oss, fake_tokenizer):
    t = _trainer(
        MultiTurnRLTrainer, {"global_batch_size": 8, "max_steps": 10, "sampling_max_tokens": 200}
    )
    with pytest.raises(ValueError) as err:
        t.estimate_cost(max_turns=1, prices=gpt_oss, tokenizer=fake_tokenizer)
    assert "rollouts_per_prompt=" in str(err.value) and "global_batch_size" in str(err.value)
    e = t.estimate_cost(
        max_turns=1, rollouts_per_prompt=4, prices=gpt_oss, tokenizer=fake_tokenizer
    )  # override fills the gap
    assert e.kind == "max" and e.max_tokens == 200


def test_unsupported_trainer_says_which_ones_are_supported():
    t = object.__new__(DPOTrainer)
    with pytest.raises(NotImplementedError, match="SFTTrainer and MultiTurnRLTrainer"):
        t.estimate_cost()


# --- reading the trainer's dataset ---------------------------------------------------------------


class FakeS3:
    def __init__(self, body, keys=None):
        self.body, self.calls, self.keys = body, [], keys or []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.body)}

    def list_objects_v2(self, Bucket, Prefix, **kw):
        return {"Contents": [{"Key": k} for k in self.keys if k.startswith(Prefix)]}


def test_load_rows_reads_every_jsonl_file_under_an_s3_prefix():
    body = b"\n".join(json.dumps({"prompt": f"p{i}"}).encode() for i in range(3))
    s3 = FakeS3(
        body, keys=["d/train/a.jsonl", "d/train/b.jsonl", "d/train/_SUCCESS", "d/val/c.jsonl"]
    )
    rows = bt.load_rows("s3://b/d/train/", FakeSMSession(s3=s3))
    assert len(rows) == 6 and s3.calls == [("b", "d/train/a.jsonl"), ("b", "d/train/b.jsonl")]
    assert len(bt.load_rows("s3://b/d/train/", FakeSMSession(s3=s3), max_rows=2)) == 2


def test_load_rows_reads_jsonl_from_s3_a_dataset_object_and_a_local_file(tmp_path):
    body = b"\n".join(json.dumps({"prompt": f"p{i}"}).encode() for i in range(5))
    s3 = FakeS3(body)
    sess = FakeSMSession(s3=s3)
    assert len(bt.load_rows("s3://b/k/train.jsonl", sess)) == 5
    assert s3.calls == [("b", "k/train.jsonl")]
    dataset = type("DataSet", (), {"source": "s3://b/k/train.jsonl"})()
    assert bt.load_rows(dataset, sess, max_rows=2) == [{"prompt": "p0"}, {"prompt": "p1"}]
    f = tmp_path / "rows.jsonl"
    f.write_bytes(body)
    assert len(bt.load_rows(str(f), None)) == 5
    assert bt.load_rows(ROWS, None) == ROWS
    with pytest.raises(ValueError, match="training_dataset"):
        bt.load_rows(None, None)


# --- training sessions ---------------------------------------------------------------------------


class FakeSvc:
    _region = "us-west-2"

    def __init__(self, resp=None):
        self._sagemaker_client = FakeSageMaker(session=resp)
        self.hub = object()

    def _get_hub_client(self):
        return self.hub


class FakeTC:
    training_session_name = "sess"
    _base_model = MODEL
    current_sequence_number = 0

    def __init__(self, svc):
        self._service_client = svc


LOOP = dict(prompts_per_step=8, rollouts_per_prompt=4, steps=10, max_tokens=200)


def test_session_before_any_step_gives_the_max_with_the_pilot_hint(gpt_oss, fake_tokenizer):
    e = bs.estimate_session_cost(
        FakeTC(FakeSvc()), dataset=ROWS, prices=gpt_oss, tokenizer=fake_tokenizer, **LOOP
    )
    assert e.kind == "max" and "run_pilot" in e.summary()


def test_session_with_a_pilot_gives_the_range(gpt_oss):
    p = PilotRun.from_tokens(
        session_name="sess",
        base_model=MODEL,
        region="us-west-2",
        prompt_tokens=400,
        response_tokens=800,
        rollouts=8,
        sample_calls=8,
        max_tokens=200,
    )
    e = bs.estimate_session_cost(FakeTC(FakeSvc()), pilot=p, prices=gpt_oss, **LOOP)
    assert e.kind == "range" and e.low < e.high


def test_session_after_real_steps_reads_its_own_billed_usage(gpt_oss):
    # 2 steps x 32 rollouts at a 200-token cap bill at most 12,800 sample tokens
    svc = FakeSvc(describe_response(4_000, 10_000, 14_000))
    e = bs.estimate_session_cost(FakeTC(svc), steps_done=2, prices=gpt_oss, **LOOP)
    assert e.kind == "range"
    assert svc._sagemaker_client.calls == [("session", "sess")]
    assert e.low == pytest.approx(5 * (0.004 * 0.12 + 0.010 * 0.30 + 0.014 * 0.36))


def test_session_estimate_without_dataset_pilot_or_steps_says_what_to_pass(gpt_oss):
    with pytest.raises(ValueError) as err:
        bs.estimate_session_cost(FakeTC(FakeSvc()), prices=gpt_oss, **LOOP)
    assert str(err.value) == (
        "There's nothing to estimate from yet. Pass dataset= for the most the run can cost before training, "
        "pilot= (the result of run_pilot) for a more accurate range, or steps_done= after some training steps "
        "to estimate from what the session has billed so far."
    )


def test_session_based_sft_keeps_the_session_prices(fake_tokenizer):
    fake = FakePricing(
        {f"USW2-MultiTurnRFT:Session-LORA-{d}-m": 1.0 for d in ("Prefill", "Sample", "Train")}
    )
    e = bs.estimate_new_session_cost(
        FakeSvc(), MODEL, dataset=ROWS, method="sft", pricing_client=fake, tokenizer=fake_tokenizer
    )
    assert e.kind == "exact" and e.detail.prices.prefill == 1.0  # not the SFT job SKU


def test_training_client_and_service_client_methods_delegate(monkeypatch, gpt_oss, fake_tokenizer):
    seen = {}
    monkeypatch.setattr(
        bs, "estimate_session_cost", lambda tc, **kw: seen.setdefault("tc", (tc, kw))
    )
    monkeypatch.setattr(
        bs, "estimate_new_session_cost", lambda svc, m, **kw: seen.setdefault("svc", (svc, m, kw))
    )
    monkeypatch.setattr(
        bs, "run_session_pilot", lambda tc, ds, **kw: seen.setdefault("pilot", (tc, ds, kw))
    )
    tc, svc = FakeTC(FakeSvc()), FakeSvc()
    TrainingClient.estimate_cost(tc, dataset=ROWS, **LOOP)
    TrainingClient.run_pilot(tc, ROWS, pilot_samples=8, max_tokens=200)
    ServiceClient.estimate_cost(svc, MODEL, dataset=ROWS, **LOOP)
    assert seen["tc"][0] is tc and seen["tc"][1]["steps"] == 10
    assert seen["pilot"][2] == {"pilot_samples": 8, "max_tokens": 200}
    assert seen["svc"][1] == MODEL


def test_service_client_estimates_a_session_before_creating_it(gpt_oss, fake_tokenizer):
    e = bs.estimate_new_session_cost(
        FakeSvc(), MODEL, dataset=ROWS, prices=gpt_oss, tokenizer=fake_tokenizer, **LOOP
    )
    assert e.kind == "max"
    e = bs.estimate_new_session_cost(
        FakeSvc(),
        MODEL,
        dataset=ROWS,
        method="sft",
        epochs=2,
        prices=gpt_oss,
        tokenizer=fake_tokenizer,
    )
    assert e.kind == "exact" and e.detail.epochs == 2


def test_run_session_pilot_passes_the_clients_own_tokenizer_and_service_client(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        bs, "run_pilot", lambda tc, ds, **kw: seen.update(tc=tc, ds=ds, kw=kw) or "pilot"
    )
    tc = FakeTC(FakeSvc())
    tc.get_tokenizer = lambda: "tok"
    assert bs.run_session_pilot(tc, ROWS, pilot_samples=8, max_tokens=200) == "pilot"
    assert seen["kw"]["tokenizer"] == "tok" and seen["kw"]["service_client"] is tc._service_client
