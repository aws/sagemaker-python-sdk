import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from sagemaker.train.budget.exceptions import PricingUnavailableError
from sagemaker.train.budget.pricing import (
    PriceCache,
    Prices,
    get_prices,
    model_id_from_arn,
    usage_type,
)
from tests.unit.train.budget.conftest import FakePricing

ARN = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/openai-reasoning-gpt-oss-20b/3.43.2"
USAGES = {
    f"USW2-MultiTurnRFT:Session-LORA-{d}-openai-reasoning-gpt-oss-20b": p
    for d, p in (("Prefill", 0.12), ("Sample", 0.30), ("Train", 0.36))
}
PASS_PRICES = "Pass your own prices with price_per_1m={'prefill': .., 'sample': .., 'train': ..} (USD per 1M tokens)."


class FailingPricing:
    def __init__(self, error):
        self.error = error

    def get_products(self, **kw):
        raise self.error


def test_model_id_from_arn_and_bare_id():
    assert model_id_from_arn(ARN) == "openai-reasoning-gpt-oss-20b"
    assert model_id_from_arn("openai-reasoning-gpt-oss-20b") == "openai-reasoning-gpt-oss-20b"
    with pytest.raises(ValueError):
        model_id_from_arn("openai/gpt-oss-20b")


def test_usage_type_prefix():
    assert usage_type("us-west-2", "Train", "m") == "USW2-MultiTurnRFT:Session-LORA-Train-m"
    assert usage_type("ap-south-1", "Train", "m") == "APS3-MultiTurnRFT:Session-LORA-Train-m"
    with pytest.raises(ValueError):
        usage_type("eu-west-1", "Train", "m")


def test_us_east_1_usage_type_carries_the_use1_prefix():
    # verified on the Price List: USE1-MultiTurnRFT:Session-LORA-Prefill-openai-reasoning-gpt-oss-20b = 0.12 USD
    assert (
        usage_type("us-east-1", "Prefill", "openai-reasoning-gpt-oss-20b")
        == "USE1-MultiTurnRFT:Session-LORA-Prefill-openai-reasoning-gpt-oss-20b"
    )
    fake = FakePricing(
        {f"USE1-MultiTurnRFT:Session-LORA-{d}-m": 1.0 for d in ("Prefill", "Sample", "Train")}
    )
    assert get_prices("m", region="us-east-1", pricing_client=fake, cache=PriceCache()).train == 1.0


def test_get_prices_from_price_list_and_cache():
    fake = FakePricing(USAGES)
    cache = PriceCache(now=lambda: 0)
    p = get_prices(ARN, pricing_client=fake, cache=cache)
    assert p == Prices(0.12, 0.30, 0.36)
    assert len(fake.calls) == 3
    get_prices(ARN, pricing_client=fake, cache=cache)
    assert len(fake.calls) == 3


def test_no_price_list_entry_says_the_model_may_be_new_and_how_to_pass_prices():
    with pytest.raises(PricingUnavailableError) as ei:
        get_prices("bogus-model", pricing_client=FakePricing({}), cache=PriceCache())
    assert str(ei.value) == (
        "The AWS Price List has no list price for bogus-model in us-west-2 yet, which can happen for a "
        "newly launched model. " + PASS_PRICES
    )
    assert "max_tokens" not in str(ei.value)  # an estimate has no token cap
    assert isinstance(ei.value, LookupError)


@pytest.mark.parametrize(
    "error, reason",
    [
        (
            ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}},
                "GetProducts",
            ),
            "An error occurred (AccessDeniedException) when calling the GetProducts operation: not authorized",
        ),
        (
            EndpointConnectionError(endpoint_url="https://api.pricing.us-east-1.amazonaws.com"),
            'Could not connect to the endpoint URL: "https://api.pricing.us-east-1.amazonaws.com"',
        ),
    ],
)
def test_a_failed_price_list_call_is_wrapped_with_the_permission_hint(error, reason):
    with pytest.raises(PricingUnavailableError) as ei:
        get_prices(ARN, pricing_client=FailingPricing(error), cache=PriceCache())
    assert str(ei.value) == (
        f"We couldn't get the list price for openai-reasoning-gpt-oss-20b in us-west-2 from the AWS Price "
        f"List: {reason}. Check that your role can call pricing:GetProducts and try again, or pass your own "
        "prices with price_per_1m={'prefill': .., 'sample': .., 'train': ..} (USD per 1M tokens)."
    )


def test_a_budget_monitor_without_a_price_also_offers_the_token_cap():
    from sagemaker.train.budget.usage import SessionMeter

    with pytest.raises(PricingUnavailableError) as ei:
        SessionMeter(
            session_name="s",
            describe_fn=lambda n: {},
            base_model="bogus-model",
            pricing_client=FakePricing({}),
        )
    assert str(ei.value) == (
        "The AWS Price List has no list price for bogus-model in us-west-2 yet, which can happen for a "
        "newly launched model. "
        + PASS_PRICES
        + " To cap on billed tokens instead, pass max_billed_tokens=N."
    )
    assert str(ei.value).count("price_per_1m") == 1


def test_an_unsupported_region_names_the_regions_with_list_prices():
    with pytest.raises(PricingUnavailableError) as ei:
        get_prices("m", region="eu-west-1", pricing_client=FakePricing({}), cache=PriceCache())
    assert str(ei.value) == (
        "Training sessions and RFT jobs have list prices in ap-south-1, us-east-1 and us-west-2, not "
        "eu-west-1. " + PASS_PRICES
    )


def test_get_prices_bad_model_string_is_pricing_unavailable():
    with pytest.raises(PricingUnavailableError):
        get_prices(
            "arn:aws:sagemaker:us-west-2:123:training-session/mock",
            pricing_client=FakePricing({}),
            cache=PriceCache(),
        )


def test_price_override():
    p = get_prices("anything", price_per_1m={"prefill": 1, "sample": 2, "train": 3})
    assert p == Prices(1.0, 2.0, 3.0)
    with pytest.raises(ValueError):
        get_prices("anything", price_per_1m={"prefill": 1})


# --- SFT jobs: one rate on the ServerlessTraining FineTuning-SFT SKU ------------------------------


def test_sft_job_usage_type_names_the_serverless_training_sku_in_its_regions():
    assert (
        usage_type("us-west-2", "Train", "openai-reasoning-gpt-oss-20b", kind="sft_job_lora")
        == "USW2-ServerlessTraining:FineTuning-SFT-LORA-openai-reasoning-gpt-oss-20b"
    )
    assert usage_type("us-east-1", "Train", "m", kind="sft_job_fullrank") == (
        "USE1-ServerlessTraining:FineTuning-SFT-FULLRANK-m"
    )
    assert usage_type("ap-northeast-1", "Train", "m", kind="sft_job_lora") == (
        "APN1-ServerlessTraining:FineTuning-SFT-LORA-m"
    )
    assert usage_type("eu-west-1", "Train", "m", kind="sft_job_lora") == (
        "EU-ServerlessTraining:FineTuning-SFT-LORA-m"
    )
    with pytest.raises(ValueError, match="SFT jobs have list prices in"):
        usage_type("ap-south-1", "Train", "m", kind="sft_job_lora")


def test_sft_job_prices_put_the_one_rate_on_train_and_zero_on_prefill_and_sample():
    # verified 11-23: gpt-oss-20b LORA 3.00 / FULLRANK 4.50 USD per 1M tokens in us-west-2
    fake = FakePricing(
        {
            "USW2-ServerlessTraining:FineTuning-SFT-LORA-openai-reasoning-gpt-oss-20b": 3.00,
            "USW2-ServerlessTraining:FineTuning-SFT-FULLRANK-openai-reasoning-gpt-oss-20b": 4.50,
        }
    )
    lora = get_prices(ARN, pricing_client=fake, kind="sft_job_lora", cache=PriceCache())
    assert lora == Prices(prefill=0.0, sample=0.0, train=3.00)
    assert len(fake.calls) == 1  # the SKU is one rate: one lookup, not three
    full = get_prices(ARN, pricing_client=fake, kind="sft_job_fullrank", cache=PriceCache())
    assert full == Prices(prefill=0.0, sample=0.0, train=4.50)
