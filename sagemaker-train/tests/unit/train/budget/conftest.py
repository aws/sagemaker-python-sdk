import json

import pytest

from sagemaker.train.budget.pricing import Prices

GPT_OSS = Prices(prefill=0.12, sample=0.30, train=0.36)


class FakePricing:
    """Fake pricing client; prices keyed by usage type, missing -> empty PriceList."""

    def __init__(self, prices: dict):
        self.prices, self.calls = prices, []

    def get_products(self, ServiceCode, Filters, MaxResults):
        usage = [f["Value"] for f in Filters if f["Field"] == "usagetype"][0]
        self.calls.append(usage)
        if usage not in self.prices:
            return {"PriceList": []}
        doc = {
            "terms": {
                "OnDemand": {
                    "t": {
                        "priceDimensions": {"d": {"pricePerUnit": {"USD": str(self.prices[usage])}}}
                    }
                }
            }
        }
        return {"PriceList": [json.dumps(doc)]}


class FakeTokenizer:
    """Whitespace tokenizer; one token per word."""

    def __init__(self):
        self.chat_template = None

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))


def describe_response(prefill=0, sample=0, train=0, status="Running"):
    return {
        "TrainingSessionDetail": {
            "TrainingSessionName": "s",
            "TrainingSessionStatus": status,
            "BillableTokenUsage": {
                "PrefillTokenCount": prefill,
                "SampleTokenCount": sample,
                "TrainingTokenCount": train,
            },
            "LastModifiedTime": "2026-11-05T20:00:00Z",
        }
    }


def describe_job_response(prefill=0, sample=0, train=0, current_step=0, status="InProgress"):
    doc = {
        "ServiceOutput": {
            "BillableTokenUsage": {
                "PrefillTokenCount": prefill,
                "SampleTokenCount": sample,
                "TrainTokenCount": train,
            },
            "ProgressInfo": {"CurrentStep": current_step},
        }
    }
    return {
        "JobName": "ob-qwen",
        "JobStatus": status,
        "JobConfigDocument": json.dumps(doc),
        "LastModifiedTime": "2026-11-13T20:00:00Z",
    }


@pytest.fixture
def gpt_oss():
    return GPT_OSS


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture(autouse=True)
def _no_local_aws_config(monkeypatch):
    """Keep these tests off any real AWS profile on the machine running them."""
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
