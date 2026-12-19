# Estimate and control the cost of a training run

`sagemaker.train.budget` answers "what will this run cost?" before you train, while you train, and against a
budget. It works on the objects you already create (a trainer, a `ServiceClient`, or a `TrainingClient`), so you
do not restate your configuration.

What you get depends on what is known when you ask:

| When you ask | Training type | Answer |
| --- | --- | --- |
| Before launch | SFT | The exact cost: every token comes from your dataset |
| Before launch | RL | The maximum: what the run costs if every response reaches your `max_tokens` cap |
| After a pilot | RL | A range, expected to 1.5x expected, from tokens measured on your own loop |
| While training | RL | A range from the tokens your session or job has billed so far |

Every figure is at public list price and covers the three billed meters of a training session or RFT job:
prefill (tokens the model reads), sample (tokens it writes), and train (tokens it is updated on). An SFT job
bills one per-token rate on every token it processes, so its estimate prices the training tokens at that rate.
RLVR jobs are billed per hour of training, not per token, and are not covered.

## Before you launch: the maximum

From a trainer:

```python
from sagemaker.train import MultiTurnRLTrainer

trainer = MultiTurnRLTrainer(
    model="openai-reasoning-gpt-oss-20b",
    agent_env="<agent Lambda ARN>",
    training_dataset="s3://<bucket>/train/",
)
print(trainer.estimate_cost(max_turns=1).summary())
# Max $X at list price if every response reaches max_tokens=4096. For a more accurate range, start a pilot job
# with max_steps=1 and the smallest batch, then estimate from it.
```

The trainer reads `global_batch_size`, `group_size`, `max_steps`, and `sampling_max_tokens` from its own
hyperparameters. `max_turns` is the most model calls your agent makes per rollout; pass `1` for a single-turn
agent.

From a session client, before any session exists:

```python
from sagemaker.train.training_session import ServiceClient

svc = ServiceClient(region="us-west-2", role_arn="<execution role ARN>")
loop = dict(prompts_per_step=32, rollouts_per_prompt=4, steps=100, max_tokens=4096)
print(svc.estimate_cost("<base model>", dataset=rows, **loop).summary())
# Max $X at list price if every response reaches max_tokens=4096. For a more accurate range, run a pilot
# (TrainingClient.run_pilot, or --pilot_samples on a recipe).
```

`rows` is a list of dicts with a `prompt` (or `question`) field, the same rows your loop samples from. For SFT,
pass `method="sft"`, `epochs`, and rows with `prompt` and `completion`; the answer is exact. An `SFTTrainer`
is priced at the SFT job rate for its `training_type` (LORA by default, or FULL).

Use the maximum to choose a `max_tokens` you can afford. Responses are usually much shorter than the cap, so the
bill lands below it.

## Get a range: run a pilot

A pilot samples your loop on a few prompts, measures the tokens, and trains nothing. It costs cents and leaves the
session ready to train.

```python
tc = svc.create_lora_training_client("<base model>")
pilot = tc.run_pilot(rows, pilot_samples=128, max_tokens=4096, prompt_fn=render)
print(tc.estimate_cost(pilot=pilot, **loop, max_budget_usd=50).summary())
# Estimated $L-$H at list price. Max $X at max_tokens=4096. This estimate uses response lengths from before
# training. Responses get longer or shorter as the model learns, so estimate again after about 5 training steps
# for a number to plan with. Fits the $50.00 budget.
```

`prompt_fn` renders a dataset row exactly the way your loop renders it for the sampler (chat template, system
prompt, reasoning settings). Without it the pilot applies the model's default chat template, which may not match
your loop.

Other ways to pilot:

- **Cookbook recipes:** add `--pilot_samples 128` to your training command. The recipe runs its own rollouts,
  prints the estimate, and stops before any training step.
- **RFT jobs:** start the job with `max_steps=1` and the smallest batch, then call `trainer.estimate_cost()` on the
  same trainer. It reads the job's billed tokens and returns the range.

## Re-estimate while you train

A pilot reads the model before training changes it. Answer length can grow or shrink as training runs, so read the
estimate again after a few steps:

```python
print(tc.estimate_cost(steps_done=5, **loop).summary())   # range from the session's billed tokens
```

For an RFT job, call `trainer.estimate_cost()` again while the job runs.

## Recommendations for accurate estimates

1. **SFT: use the exact figure.** It has no estimate in it, only your dataset and epochs.
2. **RL: pick `max_tokens` from the maximum,** then run a pilot for the range.
3. **Make the pilot look like your loop.** Same `max_tokens`, same prompt rendering (`prompt_fn`), and the same
   call shape: if your loop asks for one answer per `sample` call, so should the pilot. Prefill is billed once per
   `sample` call, so a different call shape changes the bill.
4. **Sample enough prompts.** Answer length varies between small draws on some models. 128 samples cost under a
   dollar on the models we tested and gave a stable figure; 32 were too few for one of them.
5. **Re-estimate around step 5.** This is the figure to plan on.
6. **Agent loops: pass `max_turns`,** and treat the first real step, not a sampling pilot, as the pilot. An agent
   calls the model several times per rollout and re-reads the conversation each time, which a single-turn estimate
   does not capture.
7. **Set your stop at about 90% of your real budget.** A budget stop acts after the step in flight finishes, so
   the bill can pass the cap by up to one step.
8. **Your own prices:** `price_per_1m={"prefill": ..., "sample": ..., "train": ...}` (USD per 1M tokens) is
   optional. Pass it to use your own prices (for example private pricing) instead of the list price, or in a
   region that has no list price.

## How accurate the estimates are

We compared each estimate with the final bill on single-turn RL runs of two models on a math dataset, and one agent
run. Negative means the bill came in below expected:

| Estimate | Bill compared with expected |
| --- | --- |
| Maximum before launch (single-turn) | Never exceeded; bills were 2% to 78% of it |
| Pilot before training, 128 samples | -5% and 0% on the two models |
| Pilot before training, 32 samples | -38% to +37%; on one model the bill was 57% above expected, outside the range |
| Re-estimate after step 1 | -23% to +34% (agent run: -10%) |
| Re-estimate after step 5 | -11% to +26%; never above the high figure |

Small pilots are the main source of error, which is why recommendation 4 asks for more samples and recommendation 5
asks for a second read. Your bill can be higher or lower than the estimate, mostly because response lengths change
as the model trains. An estimate is not a guarantee; the budget stop below is what protects a budget.

## Watch spend and stop at a budget

```python
from sagemaker.train.budget import BudgetGuard, SpendLogger

with SpendLogger(tc, planned_steps=100, service_client=svc), \
     BudgetGuard(svc, tc, max_budget_usd=45) as guard:
    for batch in batches:
        tc.forward_backward(batch, "cross_entropy")   # your loop
        guard.optim_step(adam_params)                 # submits optim_step, then checks the budget
```

- `SpendLogger` logs spend and the projection for the run once a minute.
- `BudgetGuard` warns at 80% and, at 100%, saves a checkpoint, stops the session, and raises
  `BudgetExceededError` with the saved model package ARN, so you can resume. Set `max_budget_usd` (USD at list
  price), `max_billed_tokens`, or both. A token budget needs no list price.
- Both run in your process. If your script crashes, nothing stops the session; for an unattended cap, tag the
  session and deploy the Budget Controls for AWS stack.

For an RFT job, pass the budget to `wait`:

```python
job = trainer.train(wait=False)
job.wait(max_budget_usd=45)
```

`wait` reads the job's billed tokens every `poll` seconds (60 by default; it has no time limit unless you pass
`timeout`), warns at 80%, and at 100% stops the job and raises
`BudgetExceededError`. Its `last_saved_state_path` is the job's output model package, which holds the
job's latest checkpoint, so you can resume from it. Pass `max_billed_tokens=N` to cap on billed tokens instead. As with `BudgetGuard`, the stop
runs only while `wait` runs. If the job hasn't stopped `stop_timeout` seconds (default 600) after the stop request,
`wait` raises anyway, the stop reason says the job is still stopping, and `last_saved_state_path` is None.

## What estimates do not include

S3 storage of checkpoints and saved weights, KMS, data transfer, compute outside the training session (your rollout
or agent environment), and taxes. Prices are public list prices at the time of the call. Your bill can be higher or
lower than the estimate, mostly because response lengths change as the model trains. An estimate is not a
guarantee. Usage counters on a session or job update about once a minute, so a read reflects work completed up to a
minute earlier.

## Limitations

- **List prices only.** Dollar figures use public list prices. Credits, discounts and private pricing are not
  applied, so if you pay less, your bill is lower than the figure shown and a dollar budget stops early. To use your
  own prices, pass `price_per_1m`, or set the budget in billed tokens with `max_billed_tokens`.
- **The stop lands after the current step.** The budget is checked about once a minute, and the training step in
  progress when the stop is sent still finishes and is billed. Your bill can go past the budget by up to one step,
  so set the budget at about 90% of what you can spend.
- **Only the session's or job's tokens are counted.** Your rollout or agent environment (for example AgentCore
  Runtime or Lambda), judge models, checkpoint storage, data transfer and taxes are not.
- **RFT user simulator.** The RFT user simulator (beta) bills Amazon Bedrock in your account directly. The budget
  controls don't see that spend.
- **`max_steps` is not a budget.** It limits the number of training steps, not the spend. A training session has
  no step limit; your loop decides when to stop.
- **Runs in your process.** `BudgetGuard`, `SpendLogger` and `AgentRFTJob.wait` run in your Python process. If the
  process stops, nothing stops the session or job. For a budget that keeps working, tag the session or job and
  deploy Budget Controls for AWS.
- **Deleted sessions.** After a session is deleted, its usage can no longer be read, so it can't be used for an
  estimate. The charge stays on your bill.
- **Not a guarantee.** Estimates, spend logs and budget stops are planning tools that run in open-source code in
  your account. They are not a guarantee of your bill.

## Where list prices come from

Prices are read from the AWS Price List (`pricing:GetProducts`). Training sessions and RFT jobs have list prices in
ap-south-1, us-east-1 and us-west-2; SFT jobs in ap-northeast-1, eu-west-1, us-east-1 and us-west-2. When the call
fails, when the Price List has no entry yet (a newly launched model), or when your region has no list price, the
estimate raises `PricingUnavailableError` and tells you to pass `price_per_1m`. A budget monitor also offers
`max_billed_tokens=N` as a way to cap on billed tokens instead.
