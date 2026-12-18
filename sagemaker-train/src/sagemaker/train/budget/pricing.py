"""List prices for training-session, RFT-job and SFT-job token dimensions.

Prices are USD per 1M tokens for the three billed dimensions (prefill, sample, train), read from the
public Price List API (``pricing:GetProducts``, us-east-1 endpoint) and cached for one hour per
``(region, model_id, kind)``. The usage type is the one Metering emits:

- training sessions and multi-turn RFT jobs:
  ``<region prefix>MultiTurnRFT:<SKU>-{Prefill|Sample|Train}-<model id>``, where the SKU is
  ``Session-LORA`` for a session and ``Finetuning-LORA`` for a job; one price per dimension.
- SFT jobs: ``<region prefix>ServerlessTraining:FineTuning-SFT-{LORA|FULLRANK}-<model id>``, one rate
  that applies to the train tokens; prefill and sample are priced at 0.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from botocore.exceptions import BotoCoreError, ClientError

from .exceptions import PricingUnavailableError

DIMS = ("prefill", "sample", "train")
PRICE_DIM = {"prefill": "Prefill", "sample": "Sample", "train": "Train"}
USAGE_KEY = {
    "prefill": "PrefillTokenCount",
    "sample": "SampleTokenCount",
    "train": "TrainingTokenCount",
}
# Price List usage-type prefix per region, per billed service.
REGION_PREFIX = {"us-east-1": "USE1-", "us-west-2": "USW2-", "ap-south-1": "APS3-"}
SFT_JOB_REGION_PREFIX = {
    "us-east-1": "USE1-",
    "us-west-2": "USW2-",
    "ap-northeast-1": "APN1-",
    "eu-west-1": "EU-",
}
# Billing kind -> (service in the usage type, SKU).
SKU = {
    "session": ("MultiTurnRFT", "Session-LORA"),
    "mtrl_job": ("MultiTurnRFT", "Finetuning-LORA"),
    "sft_job_lora": ("ServerlessTraining", "FineTuning-SFT-LORA"),
    "sft_job_fullrank": ("ServerlessTraining", "FineTuning-SFT-FULLRANK"),
}
_SERVICE = {
    "MultiTurnRFT": ("Training sessions and RFT jobs", REGION_PREFIX),
    "ServerlessTraining": ("SFT jobs", SFT_JOB_REGION_PREFIX),
}


@dataclass(frozen=True)
class Prices:
    """USD per 1M tokens."""

    prefill: float
    sample: float
    train: float

    def per_token(self, dim: str) -> float:
        """Price per token for ``dim``."""
        return getattr(self, dim) / 1e6

    def max(self) -> float:
        """Highest of the three per-million-token rates."""
        return max(self.prefill, self.sample, self.train)

    def as_dict(self) -> dict:
        """Rates keyed by dimension."""
        return {d: getattr(self, d) for d in DIMS}


def model_id_from_arn(model: str) -> str:
    """Hub-content ARN -> model id; a bare id passes through."""
    sep = "/Model/"
    if sep not in model:
        if not model or ":" in model or "/" in model:
            raise ValueError(f"not a hub-content ARN or model id: {model}")
        return model
    tail = model.split(sep, 1)[1]
    model_id = tail.rsplit("/", 1)[0] if "/" in tail else tail
    if not model_id:
        raise ValueError(f"empty model id in {model}")
    return model_id


def _is_single_rate(kind: str) -> bool:
    return SKU[kind][0] == "ServerlessTraining"


def usage_type(region: str, dim: str, model_id: str, kind: str = "session") -> str:
    """Price List usage type for a region, dimension, model and billing kind."""
    if kind not in SKU:
        raise ValueError(f"no Price List usage type known for billing kind {kind!r}")
    service, sku = SKU[kind]
    what, prefixes = _SERVICE[service]
    if region not in prefixes:
        regions = sorted(prefixes)
        raise ValueError(
            f"{what} have list prices in {', '.join(regions[:-1])} and {regions[-1]}, not {region}."
        )
    if _is_single_rate(kind):
        return f"{prefixes[region]}{service}:{sku}-{model_id}"
    return f"{prefixes[region]}{service}:{sku}-{dim}-{model_id}"


class PriceCache:
    """In-memory cache of looked-up prices; an entry expires ``ttl_seconds`` after it is stored."""

    def __init__(self, ttl_seconds: float = 3600, now=time.time):
        self.ttl, self.now, self._d = ttl_seconds, now, {}

    def get(self, key):
        """Return the cached value for ``key``, or None if missing or expired."""
        hit = self._d.get(key)
        if hit and hit[0] > self.now():
            return hit[1]
        return None

    def put(self, key, value):
        """Store ``value`` under ``key`` until the TTL expires."""
        self._d[key] = (self.now() + self.ttl, value)


_CACHE = PriceCache()


def _pricing_client():
    import boto3

    return boto3.client("pricing", region_name="us-east-1")


def _price_list_lookup(client, region: str, usage: str) -> float | None:
    filters = [
        {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
        {"Type": "TERM_MATCH", "Field": "usagetype", "Value": usage},
    ]
    r = client.get_products(ServiceCode="AmazonSageMaker", Filters=filters, MaxResults=1)
    for doc in r.get("PriceList", []):
        doc = json.loads(doc) if isinstance(doc, str) else doc
        for term in doc["terms"].get("OnDemand", {}).values():
            for pd in term["priceDimensions"].values():
                return float(pd["pricePerUnit"]["USD"])
    return None


def _lookup(client, region: str, usage: str, model_id: str) -> float:
    """One Price List read; a failed call and a missing entry each get their own customer-facing error."""
    try:
        price = _price_list_lookup(client, region, usage)
    except (ClientError, BotoCoreError) as e:
        reason = str(e).rstrip(".")
        raise PricingUnavailableError(
            f"We couldn't get the list price for {model_id} in {region} from the AWS Price List: {reason}.",
            hint=(
                "Check that your role can call pricing:GetProducts and try again, or pass your own prices "
                "with price_per_1m={'prefill': .., 'sample': .., 'train': ..} (USD per 1M tokens)."
            ),
        ) from e
    if price is None:
        raise PricingUnavailableError(
            f"The AWS Price List has no list price for {model_id} in {region} yet, which can happen for a "
            "newly launched model."
        )
    return price


def get_prices(
    model: str,
    region: str = "us-west-2",
    pricing_client=None,
    cache: PriceCache | None = None,
    price_per_1m: dict | None = None,
    kind: str = "session",
) -> Prices:
    """List prices for a model, or the caller's own prices via ``price_per_1m``.

    ``kind`` picks the SKU: ``"session"`` (a training session), ``"mtrl_job"`` (a multi-turn RFT job),
    ``"sft_job_lora"`` or ``"sft_job_fullrank"`` (an SFT job, by its PEFT setting).

    Raises:
        PricingUnavailableError: the Price List call failed, has no entry for the model in the region, or the
            region has no list prices.
    """
    if price_per_1m is not None:
        missing = [d for d in DIMS if d not in price_per_1m]
        if missing:
            raise ValueError(f"price_per_1m needs all of {DIMS}; missing {missing}")
        return Prices(**{d: float(price_per_1m[d]) for d in DIMS})
    try:
        model_id = model_id_from_arn(model)
    except ValueError as e:
        raise PricingUnavailableError(f"{e}.") from e
    cache = cache or _CACHE
    key = (region, model_id, kind)
    hit = cache.get(key)
    if hit:
        return hit
    try:
        usages = {d: usage_type(region, PRICE_DIM[d], model_id, kind) for d in DIMS}
    except ValueError as e:
        raise PricingUnavailableError(str(e)) from e
    client = pricing_client or _pricing_client()
    if _is_single_rate(kind):
        rate = _lookup(client, region, usages["train"], model_id)
        prices = Prices(prefill=0.0, sample=0.0, train=rate)
    else:
        prices = Prices(**{d: _lookup(client, region, usages[d], model_id) for d in DIMS})
    cache.put(key, prices)
    return prices
