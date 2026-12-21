"""``trainer.estimate_cost()``: the estimate built from a trainer the customer already configured.

The trainer holds the model, the training dataset and the hub-published hyperparameters, so nothing is retyped.
Before ``train()`` the answer is the exact cost (SFT) or the most the run can bill (RL). After ``train()`` on a
multi-turn RFT trainer, the answer is a range read from the job's billed usage.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .surface import Estimate, RunConfig, estimate_cost

# Hub knob names differ by model and technique; the first one present wins.
_KNOBS = {
    "epochs": ("max_epochs", "epochs", "num_epochs"),
    "prompts_per_step": ("global_batch_size", "batch_size"),
    "rollouts_per_prompt": (
        "group_size",
        "num_generations",
        "number_of_generations",
        "rollouts_per_prompt",
    ),
    "steps": ("max_steps",),
    "max_tokens": ("sampling_max_tokens", "max_new_tokens", "max_tokens"),
}
_RL_FIELDS = ("prompts_per_step", "rollouts_per_prompt", "steps", "max_tokens")
_AGENT_RFT_JOB_CATEGORY = "AgentRFT"


def _kind(trainer) -> tuple[str, str]:
    """(method, billing) for the trainer types the estimate supports."""
    from sagemaker.train.multi_turn_rl_trainer import MultiTurnRLTrainer
    from sagemaker.train.rlvr_trainer import RLVRTrainer
    from sagemaker.train.sft_trainer import SFTTrainer

    if isinstance(trainer, MultiTurnRLTrainer):
        return "rl", "mtrl_job"
    if isinstance(trainer, RLVRTrainer):
        raise NotImplementedError(
            "RLVR jobs are billed per hour of training, not per token, so estimate_cost doesn't cover them."
        )
    if isinstance(trainer, SFTTrainer):
        return "sft", _sft_billing(trainer)
    raise NotImplementedError(
        f"estimate_cost supports SFTTrainer and MultiTurnRLTrainer, not {type(trainer).__name__}"
    )


def _sft_billing(trainer) -> str:
    """The SFT job SKU follows the trainer's PEFT setting (``training_type``: LORA by default, or FULL)."""
    training_type = getattr(trainer, "training_type", None)
    value = getattr(training_type, "value", training_type)
    return "sft_job_fullrank" if str(value).upper() == "FULL" else "sft_job_lora"


def _hyperparameters(trainer) -> dict:
    hp = getattr(trainer, "hyperparameters", None)
    if hp is None:
        return {}
    return dict(hp.to_dict()) if hasattr(hp, "to_dict") else dict(hp)


def _pick(hp: dict, field: str):
    for name in _KNOBS[field]:
        value = hp.get(name)
        if value not in (None, ""):
            return int(float(value))
    return None


def load_rows(source: Any, sagemaker_session, max_rows: int | None = None) -> list:
    """Rows of a trainer's dataset: a list, a local JSONL/JSON file, an ``s3://`` URI, or a DataSet with ``source``."""
    if source is None:
        raise ValueError("the trainer has no training_dataset; pass dataset= to estimate_cost")
    if isinstance(source, (list, tuple)):
        return list(source)[:max_rows] if max_rows else list(source)
    uri = getattr(source, "source", source)
    if not isinstance(uri, str) or not uri:
        raise ValueError(
            f"cannot read rows from {type(source).__name__}; pass dataset= as a list of rows"
        )
    if uri.startswith("s3://"):
        bucket, _, key = uri[5:].partition("/")
        boto_session = getattr(sagemaker_session, "boto_session", None)
        if boto_session is None:
            import boto3

            boto_session = boto3.Session()
        s3 = boto_session.client("s3")
        if not key or key.endswith(
            "/"
        ):  # a prefix: every .jsonl / .json file under it, in key order
            keys, token = [], None
            while True:
                page = s3.list_objects_v2(
                    Bucket=bucket, Prefix=key, **({"ContinuationToken": token} if token else {})
                )
                keys += [o["Key"] for o in page.get("Contents", [])]
                token = page.get("NextContinuationToken")
                if not token:
                    break
            keys = sorted(k for k in keys if k.endswith((".jsonl", ".json")))
            if not keys:
                raise ValueError(f"no .jsonl or .json files under {uri}")
        else:
            keys = [key]
        rows = []
        for k in keys:
            rows += _parse(s3.get_object(Bucket=bucket, Key=k)["Body"].read().decode("utf-8"))
            if max_rows and len(rows) >= max_rows:
                break
        return rows[:max_rows] if max_rows else rows
    if os.path.exists(uri):
        with open(uri, encoding="utf-8") as f:
            rows = _parse(f.read())
        return rows[:max_rows] if max_rows else rows
    raise ValueError(f"training_dataset {uri!r} is not an s3:// URI or a local file")


def _parse(text: str) -> list:
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(stripped)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _region(trainer) -> str:
    sess = getattr(trainer, "sagemaker_session", None)
    return (
        getattr(sess, "boto_region_name", None)
        or getattr(getattr(sess, "boto_session", None), "region_name", None)
        or "us-west-2"
    )


def estimate_trainer_cost(
    trainer,
    *,
    dataset: Any = None,
    max_rows: int | None = None,
    job: Any = None,
    max_turns: int | None = None,
    context_limit: int | None = None,
    max_budget_usd: float | None = None,
    sagemaker_client=None,
    **kwargs,
) -> Estimate:
    """See ``BaseTrainer.estimate_cost``."""
    method, billing = _kind(trainer)
    hp = _hyperparameters(trainer)
    overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in _KNOBS}
    picked = {f: overrides.get(f, _pick(hp, f)) for f in _KNOBS}
    base_model = getattr(trainer, "_model_arn", None) or getattr(trainer, "_model_name", None)
    region = _region(trainer)
    is_mtrl = billing == "mtrl_job"

    if method == "rl":
        missing = [f for f in _RL_FIELDS if picked[f] is None]
        if missing:
            raise ValueError(
                f"could not find {', '.join(missing)} in this trainer's hyperparameters "
                f"({', '.join(sorted(hp)) or 'none'}); pass them, e.g. "
                + ", ".join(f"{f}=..." for f in missing)
            )

    job = job if job is not None else getattr(trainer, "_latest_job", None)
    if job is not None and is_mtrl:
        name = getattr(job, "job_name", job)
        sess = getattr(trainer, "sagemaker_session", None)
        client = sagemaker_client or getattr(sess, "sagemaker_client", None)
        if client is None:
            from sagemaker.core.utils.utils import SageMakerClient

            client = SageMakerClient(region_name=region).sagemaker_client
        cfg = RunConfig(
            base_model=base_model,
            method="rl",
            dataset=[],
            region=region,
            billing=billing,
            **{f: picked[f] for f in _RL_FIELDS},
        )
        return estimate_cost(
            cfg,
            session=name,
            job_category=_AGENT_RFT_JOB_CATEGORY,
            sagemaker_client=client,
            max_budget_usd=max_budget_usd,
            **kwargs,
        )

    if method == "rl" and is_mtrl and max_turns is None:
        raise ValueError(
            "To estimate an agent run, we need the most model calls your agent makes in one rollout. Pass "
            "max_turns=N, or 1 if your agent makes a single call. The job configuration doesn't include this "
            "number, so we can't read it for you."
        )
    rows = dataset if dataset is not None else trainer.training_dataset
    rows = load_rows(rows, getattr(trainer, "sagemaker_session", None), max_rows)
    cfg = RunConfig(
        base_model=base_model,
        method=method,
        dataset=rows,
        region=region,
        billing=billing,
        max_turns=max_turns or 1,
        context_limit=context_limit,
        epochs=picked["epochs"] or 1,
        **({f: picked[f] for f in _RL_FIELDS} if method == "rl" else {}),
    )
    return estimate_cost(cfg, max_budget_usd=max_budget_usd, **kwargs)


__all__ = ["estimate_trainer_cost", "load_rows"]
