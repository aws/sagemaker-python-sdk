# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Run a hyperparameter sweep inside its SageMaker Processing job.

Runs a hyperparameter sweep inside a SageMaker Processing job, started by
``HyperparameterOptimizer.optimize()``. Each trial is one serverless fine-tune followed by one
evaluation of the model package that fine-tune produced; the evaluation score
is the objective. Up to budget.max_concurrent_trials trials run at once.

The sweep is resumable. Every finished trial is appended to a manifest that the
job syncs to S3, and relaunching continues from that manifest.

A failed trial is retried up to budget.max_retries_per_trial times. After that the
sweep stops starting trials, lets the running ones finish, and halts.

Run as ``python -m sagemaker.train.hyperparameter_optimization._sweep`` by
:mod:`._job_entrypoint`; never imported by user code.

Environment variables read here, all set for the job (named keys only):

* ``HPO_CONFIG_PATH``: the staged, approved sweep_config.json
* ``HPO_CONFIG_SHA256``: SHA-256 of those bytes
* ``HPO_PROJECT_DIR``: the job's working copy of the project directory
* ``HPO_LINEAGE_SOURCE_ARN``: the Processing job's ARN, for lineage links
"""

import logging
import os
import signal
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from botocore.exceptions import ClientError
import boto3

from sagemaker.core.helper.session_helper import Session
from sagemaker.core.resources import ModelPackageGroup

from sagemaker.train.hyperparameter_optimization import _config

from sagemaker.train.hyperparameter_optimization import _search_space as search_space
from sagemaker.train.hyperparameter_optimization._asha import (
    AshaConfig,
    AshaController,
    asha_metric_for,
    readings_are_usable,
)
from sagemaker.train.hyperparameter_optimization._manifest import (
    PRUNED_STATUS,
    STARTED_STATUS,
    Manifest,
    config_path_for,
    frozen_config,
    make_record,
    manifest_path_for,
    resolve_sweep_id,
    trials_dir_for,
    write_sweep_config,
)
from sagemaker.train.hyperparameter_optimization._optimizer_adapter import OptimizerAdapter
from sagemaker.train.hyperparameter_optimization._scorer import EvalScoreScorer, FineTuneLossScorer
from sagemaker.train.hyperparameter_optimization._trial_runner import (
    EvaluationSpec,
    NothingToAdopt,
    TrialAborted,
    TrialError,
    TrialRunner,
)

LOG = logging.getLogger("sweep")

# The Sweep


class NotInLaunchedJob(RuntimeError):
    """This is not the Processing job optimize() started with this config."""


_REFUSAL = (
    f"the sweep runs only inside the Processing job HyperparameterOptimizer.optimize() starts. "
    f"{_config.NOTHING_SUBMITTED}"
)


def cost_preview(manifest, n_trials):
    """Project the cost from measured trials.

    Informational; budget.max_trials is the limit, and it never stops a trial
    already running.
    """
    completed = manifest.completed()
    if not completed:
        return "no completed trials yet; nothing to project from."
    spent = manifest.total_billable_tokens()
    # Summed over each completed trial's records, since a re-attempt's record holds
    # only the tokens its earlier attempts had not already counted.
    per_trial = [
        sum(
            (r.get("ft_billable_tokens") or 0) + (r.get("eval_billable_tokens") or 0)
            for r in manifest.records
            if r.get("trial_index") == c["trial_index"]
        )
        for c in completed
    ]
    mean = sum(per_trial) / len(per_trial)
    remaining = max(n_trials - len(manifest.finished()), 0)
    lines = [
        f"measured so far: {len(completed)} scored trial(s), {spent:,} billable tokens",
        f"mean per trial:  {mean:,.0f} tokens",
        f"projection:      {mean * n_trials:,.0f} tokens for {n_trials} trials "
        f"({remaining} still to run, about {mean * remaining:,.0f} more)",
    ]
    if any(t == 0 for t in per_trial):
        lines.append(
            "NOTE: at least one trial reported no token count, so the projection "
            "understates the real total."
        )
    return "\n".join(lines)


def final_report(manifest, n_trials, maximize=True, evaluation=None):
    """What the sweep found, for a human. Built entirely from the manifest."""
    # Started records would list every trial twice.
    records = [r for r in manifest.records if r.get("status") != STARTED_STATUS]
    completed = manifest.completed()
    lines = ["", "HYPERPARAMETER SWEEP", "=" * 72]

    if evaluation is not None:
        pinned = evaluation.fingerprint()
        described = ", ".join(
            f"{name}={pinned[name]}"
            for name in ("dataset", "sample_record_count", "judge_model", "inference_params")
            if pinned.get(name) is not None
        )
        lines.append(
            f"objective: {pinned['objective_metric']} from criteria "
            f"{pinned['evaluation_criteria']}"
            f"{' (' + described + ')' if described else ''}, "
            f"{'maximized' if pinned.get('maximize') else 'minimized'}, "
            f"identical for every trial"
        )

    best = manifest.best(maximize=maximize)
    if best is None:
        lines += ["", "no trial has been scored yet."]
    else:
        lines += [
            "",
            f"best trial {best['trial_index']}: objective {best['objective']}",
        ]
        for name in sorted(best["candidate"]):
            lines.append(f"    {name} = {best['candidate'][name]}")
        if best.get("output_model_package_arn"):
            lines.append(f"    model package: {best['output_model_package_arn']}")

    stopped_early = sum(1 for r in records if r.get("status") == PRUNED_STATUS)
    lines += [
        "",
        f"trials ({len(completed)} scored, {stopped_early} stopped early, of {n_trials} targeted)",
        "-" * 72,
    ]
    lines.append(f"{'trial':>5}  {'status':<10}  {'objective':>12}  {'tokens':>12}  candidate")
    for record in records:
        objective = record.get("objective")
        tokens = (record.get("ft_billable_tokens") or 0) + (record.get("eval_billable_tokens") or 0)
        candidate = ", ".join(f"{k}={v}" for k, v in sorted(record["candidate"].items()))
        lines.append(
            f"{record['trial_index']:>5}  {record['status']:<10}  "
            f"{objective if objective is not None else '-':>12}  {tokens:>12,}  {candidate}"
        )

    # Pruned is deliberate (early stopping), not a failure, so it is not listed here.
    failed = [r for r in records if r.get("status") not in ("Completed", PRUNED_STATUS)]
    if failed:
        lines += ["", f"{len(failed)} failed attempt(s) — each one still cost tokens:"]
        for record in failed:
            lines.append(
                f"  trial {record['trial_index']} "
                f"({record.get('ft_job_name') or 'no job recorded'}): "
                f"{record.get('failure_reason')}"
            )

    pruned = [r for r in records if r.get("status") == PRUNED_STATUS]
    if pruned:
        lines += ["", f"{len(pruned)} trial(s) stopped early, before their evaluation:"]
        for record in pruned:
            lines.append(
                f"  trial {record['trial_index']} ({record.get('ft_job_name')}): "
                f"{(record.get('ft_billable_tokens') or 0):,} tokens spent, "
                f"the evaluation skipped"
            )

    lines += ["", "spend", "-" * 72, cost_preview(manifest, n_trials)]

    lines += ["", f"manifest: {manifest.path}", ""]
    return "\n".join(lines)


class StopInFlightOnExit:
    """Stops the trials' jobs if the sweep is interrupted or errors unexpectedly.

    ``trial_indexes`` is a list, or a zero-argument callable returning one ("what
    is in flight now").

    Signal handlers install only on the main thread (the sweep loop); worker
    threads use this for exceptions only.

    ``abort_all`` is for the sweep loop's instance only: it first tells the runner
    to abort so no worker submits after the stop. A worker's instance must not.
    """

    def __init__(self, runner, trial_indexes, abort_all=False):
        self.runner = runner
        self._trial_indexes = trial_indexes
        self._abort_all = abort_all
        self._previous_handlers = {}
        #: A signal stops, then raises KeyboardInterrupt into __exit__; stop only once.
        self._stopped = False

    def _indexes(self):
        indexes = self._trial_indexes
        return list(indexes() if callable(indexes) else indexes)

    def __enter__(self):
        """Install the stop handlers."""
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_handlers[signal_number] = signal.signal(
                    signal_number, self._on_signal
                )
            except (ValueError, OSError):
                # Not the main thread, or a platform without it. Nothing to undo.
                pass
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Restore the handlers that were in place before."""
        for signal_number, handler in self._previous_handlers.items():
            try:
                signal.signal(signal_number, handler)
            except (ValueError, OSError):
                pass
        # ANY exception: TrialError is caught earlier, so anything here is unexpected
        # and the jobs are still billing. _stop is idempotent.
        if exc_type is not None:
            # TrialAborted still stops (race after the listing) but is expected.
            self._stop(quiet=exc_type is TrialAborted)
        return False

    def _on_signal(self, signal_number, frame):
        LOG.warning(
            "interrupted (signal %s); stopping trials %s before exiting",
            signal_number,
            self._indexes(),
        )
        self._stop()
        raise KeyboardInterrupt

    def _stop(self, quiet=False):
        if self._stopped:
            return
        self._stopped = True
        # Abort first, so no worker submits right after its jobs were stopped.
        request_abort = getattr(self.runner, "request_abort", None)
        if self._abort_all and request_abort is not None:
            request_abort()
        for trial_index in self._indexes():
            try:
                stopped = self.runner.stop_trial_jobs(trial_index)
            except Exception as exc:  # noqa: BLE001 — we are already on the way out
                LOG.error("could not stop trial %d's jobs: %s", trial_index, exc)
                continue
            if stopped:
                LOG.warning("stopped %s so it is no longer billing", ", ".join(stopped))
            else:
                (LOG.debug if quiet else LOG.info)("nothing was running for trial %d", trial_index)


class SweepHalted(RuntimeError):
    """A trial failed, so the sweep stopped.

    Not a crash: the manifest is intact and every scored trial is preserved.
    Re-running the script re-attempts the trial that failed.
    """


def attempts_since_last_score(records):
    """How many attempts have been made since the most recent one that scored.

    The attempt ceiling resets on progress, so it is measured against this rather
    than the manifest's length (which spans every resume and would brick resumes).

    Scored = status ``Completed`` with an objective, as in ``Manifest.completed``.
    Started records are skipped; the caller adds attempts in flight.
    """
    ended = [r for r in records if r.get("status") != STARTED_STATUS]
    for offset, record in enumerate(reversed(ended), start=1):
        if record.get("status") == "Completed" and record.get("objective") is not None:
            return offset - 1
    return len(ended)


def attempts_started(records):
    """Attempts started across every launch, counting any still in flight.

    A Started record opens an attempt and counts it; another Started record while
    that attempt is open (the evaluation's, written once its job exists) continues
    it. An end record closes it. An end record with no open attempt counts by
    itself (pre-Started-record manifests).
    """
    total = 0
    open_attempt = {}  # trial_index -> a Started record has no end record yet
    for record in records:
        index = record.get("trial_index")
        if record.get("status") == STARTED_STATUS:
            if not open_attempt.get(index):
                total += 1
            open_attempt[index] = True
        elif open_attempt.get(index):
            open_attempt[index] = False
        else:
            total += 1
    return total


def run_sweep(  # pylint: disable=too-many-statements
    manifest,
    optimizer,
    runner,
    scorer,
    n_trials,
    objective_source="eval_score",
    max_concurrent_trials=1,
    max_trials=None,
    max_retries_per_trial=0,
):
    """Run trials until ``n_trials`` of them have finished.

    A trial is finished when it is scored or stopped early by ASHA, so early stops
    count toward ``n_trials`` and the sweep never starts more than ``n_trials``
    trials (plus retries). At least one trial must score.

    Up to ``max_concurrent_trials`` trials run at once on worker threads. Only this
    thread writes end records, tells the searcher, and commits early-stopping
    readings; workers only run ``_run_one_trial``.

    A failed trial is re-attempted (same index and candidate) up to
    ``max_retries_per_trial`` times; then no new trial starts, in-flight trials
    finish and are recorded, and :class:`SweepHalted` is raised. Same when
    ``max_trials`` or the attempt ceiling stops the sweep short.

    Unfinished trials from a previous launch go first. One whose latest record is
    Started is adopted with no limit applied (it may already be billing). An adopt
    never submits: with nothing running, the trial goes back through the normal
    re-attempt path without counting as a failure.

    The limits are taken as given: sweep_config.validate already bounds them.
    """
    # A runner reused after an interrupt still has its abort flag set and would abort every trial.
    clear_abort = getattr(runner, "clear_abort", None)
    if clear_abort is not None:
        clear_abort()

    finished = len(manifest.finished())
    if finished >= n_trials and manifest.completed():
        LOG.info(
            "manifest already holds %d/%d finished trial(s); nothing to do", finished, n_trials
        )
        return manifest.records
    scored = len(manifest.completed())

    # Only SCORED trials are replayed: a failure is infrastructure, not a bad candidate.
    optimizer.replay(manifest.completed())

    LOG.info(
        "targeting %d scored trial(s), up to %d at a time; %d scored / %d attempted so far",
        n_trials,
        max_concurrent_trials,
        scored,
        attempts_started(manifest.records),
    )

    # Stops a configuration that never scores from submitting forever.
    attempt_ceiling = 3 * n_trials

    # (trial_index, candidate, adopt_only). adopt_only marks a trial whose latest
    # record is Started: its attempt is already counted and may still be running.
    queue = [
        (r["trial_index"], dict(r["candidate"]), r.get("status") == STARTED_STATUS)
        for r in manifest.unfinished()
    ]
    # Adopts first (stable sort): an adopt may be billing right now.
    queue.sort(key=lambda entry: not entry[2])
    failures = {}  # trial_index -> failures in THIS launch
    in_flight = {}  # future -> trial_index
    # Trial indexes from pick until result handled; wider than in_flight so an
    # interruption at either edge still stops the trial.
    launching = set()
    stop_reason = None
    previewed = False

    def limit_reached():
        """Why no new attempt may start, or None."""
        records = manifest.records
        if max_trials is not None and attempts_started(records) >= max_trials:
            return (
                f"budget.max_trials ({max_trials}) attempts have been started, counting "
                f"retries, failures and prunes, and only {len(manifest.finished())} "
                f"of {n_trials} trials have finished."
            )
        stalled = attempts_since_last_score(records) + len(in_flight)
        if stalled >= attempt_ceiling:
            return (
                f"{stalled} attempt(s) have been made since the last trial scored, and "
                f"only {len(manifest.finished())} of {n_trials} trials have finished, so "
                f"the sweep is stopping rather than spending further. Prunes with no "
                f"scores point at the rungs or the cutoff; failures point at the "
                f"reason on the last record."
            )
        return None

    pool = ThreadPoolExecutor(max_workers=max_concurrent_trials, thread_name_prefix="trial")
    try:
        # An interruption from here on must not leave a job billing.
        with StopInFlightOnExit(
            runner, lambda: sorted(set(in_flight.values()) | launching), abort_all=True
        ):
            while True:
                while len(in_flight) < max_concurrent_trials:
                    # ANY adopt in the queue, not only the head: a retry put back
                    # this launch must not hold up a job that may be billing.
                    adopt_at = next((i for i, entry in enumerate(queue) if entry[2]), None)
                    if adopt_at is not None:
                        # Adopt: no new attempt, so no limit applies.
                        trial_index, candidate, _ = queue.pop(adopt_at)
                        may_have_existing_job = True
                        adopt_only = True
                        LOG.info("picking up trial %d, which may still be running", trial_index)
                        launching.add(trial_index)
                    else:
                        adopt_only = False
                        if stop_reason is not None:
                            break
                        if len(manifest.finished()) + len(in_flight) >= n_trials:
                            break
                        stop_reason = limit_reached()
                        if stop_reason is not None:
                            break
                        if queue:
                            # A failed trial; the earlier attempt may have left a job.
                            trial_index, candidate, _ = queue.pop(0)
                            may_have_existing_job = True
                            LOG.info("re-attempting trial %d: %s", trial_index, candidate)
                        else:
                            trial_index = manifest.next_trial_index()
                            candidate = optimizer.propose(trial_index)
                            may_have_existing_job = False
                            LOG.info("trial %d proposal: %s", trial_index, candidate)
                        launching.add(trial_index)
                        # Durable before anything is submitted: reserves the index
                        # and lets a relaunch find this trial if the job dies.
                        manifest.start_trial(candidate, trial_index=trial_index)
                    # A relaunch adopts the evaluation the manifest recorded
                    # rather than paying for another.
                    known_evaluation = (
                        manifest.submitted_evaluation(trial_index)
                        if may_have_existing_job
                        else None
                    )
                    future = pool.submit(
                        _run_trial_guarded,
                        runner,
                        scorer,
                        candidate,
                        trial_index,
                        objective_source,
                        may_have_existing_job,
                        adopt_only,
                        known_evaluation,
                    )
                    in_flight[future] = trial_index

                if not in_flight:
                    break
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                # Collect every result in the batch before raising the first error,
                # so finished trials are still recorded.
                results, first_error = [], None
                for future in done:
                    trial_index = in_flight.pop(future)
                    try:
                        record, nothing_to_adopt = future.result()
                    except (KeyboardInterrupt, SystemExit):
                        # An interrupt is not a trial failure: leave now, not after the batch.
                        raise
                    except BaseException as exc:  # noqa: BLE001 — re-raised below
                        # Left in `launching`, so the stop on the way out covers it.
                        if first_error is None:
                            first_error = exc
                        continue
                    results.append((trial_index, record, nothing_to_adopt))

                for trial_index, record, nothing_to_adopt in results:
                    for name_key, tokens_key in (
                        ("ft_job_name", "ft_billable_tokens"),
                        ("eval_job_name", "eval_billable_tokens"),
                    ):
                        if record.get(name_key) and record.get(tokens_key) is not None:
                            # The same job can appear in an earlier record: an
                            # interrupted attempt that never submitted, or a re-attempt
                            # that adopted a finished fine-tune or evaluation. That
                            # record may hold a partial count (an evaluation left
                            # running when the sweep lost sight of it), so subtract
                            # what was already counted rather than dropping this one.
                            counted = sum(
                                r.get(tokens_key) or 0
                                for r in manifest.records
                                if r.get(name_key) == record[name_key]
                            )
                            record[tokens_key] = max(record[tokens_key] - counted, 0)
                    # Durable BEFORE anything else happens, including a halt.
                    manifest.append(record)
                    launching.discard(trial_index)
                    LOG.info(
                        "trial %d %s objective=%s",
                        record["trial_index"],
                        record["status"],
                        record["objective"],
                    )

                    # Rung readings join the ASHA baseline only once the outcome is
                    # known, gated by the same predicate a resume uses.
                    asha = getattr(runner, "asha", None)
                    if asha is not None and readings_are_usable(record):
                        asha.commit_rungs(record.get("asha_rungs"))

                    if nothing_to_adopt:
                        # Not a failure; queued as an ordinary re-attempt, so limits
                        # apply and a Started record is written first.
                        optimizer.discard(trial_index)
                        LOG.info(
                            "trial %d had nothing running to adopt; queued to be " "re-attempted",
                            trial_index,
                        )
                        queue.append((trial_index, dict(record["candidate"]), False))
                        continue

                    if record["status"] == PRUNED_STATUS:
                        # Not a failure; it counts toward n_trials like a scored
                        # trial. The searcher hears nothing. Its partial fine-tune
                        # still bills.
                        optimizer.discard(trial_index)
                        continue

                    if record["status"] != "Completed":
                        optimizer.discard(trial_index)
                        failures[trial_index] = failures.get(trial_index, 0) + 1
                        if failures[trial_index] <= max_retries_per_trial:
                            LOG.warning(
                                "trial %d failed (%s); retry %d of %d",
                                trial_index,
                                record["failure_reason"],
                                failures[trial_index],
                                max_retries_per_trial,
                            )
                            queue.append((trial_index, dict(record["candidate"]), False))
                        elif stop_reason is None:
                            relaunch = f"relaunch the sweep to re-attempt trial {trial_index}."
                            stop_reason = (
                                f"trial {trial_index} failed {failures[trial_index]} "
                                f"time(s), the last with: {record['failure_reason']}. "
                                f"{len(manifest.completed())} scored trial(s) are "
                                f"preserved in {manifest.path}; {relaunch}"
                            )
                        continue

                    # From the RECORD, not from the proposal. An adopted job may have
                    # run a different candidate, and `candidate_actually_run`
                    # reconciles that into the record — so telling the searcher the
                    # proposal would pair the score with hyperparameters that did
                    # not produce it.
                    optimizer.observe(trial_index, record["candidate"], float(record["objective"]))

                    # Once per run, as soon as there is something real to measure.
                    if not previewed:
                        previewed = True
                        LOG.info(
                            "cost so far and projection:\n%s", cost_preview(manifest, n_trials)
                        )

                if first_error is not None:
                    # An unexpected error propagates; StopInFlightOnExit then stops
                    # every trial still in flight.
                    raise first_error
    except BaseException:
        # Workers cannot be killed; their jobs were just stopped. Do not wait.
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()

    if len(manifest.finished()) < n_trials:
        raise SweepHalted(stop_reason)
    if not manifest.completed():
        raise SweepHalted(
            stop_reason
            or f"all {n_trials} trial(s) were stopped early and none scored, so there is "
            f"no best trial. Raise budget.n_trials and relaunch to run more."
        )
    return manifest.records


def _run_trial_guarded(
    runner,
    scorer,
    candidate,
    trial_index,
    objective_source,
    may_have_existing_job,
    adopt_only=False,
    known_evaluation=None,
):
    """One trial on a worker thread, with its own jobs stopped on an unexpected error.

    Returns ``(record, nothing_to_adopt)``; ``nothing_to_adopt`` is True only for an
    adopt that found no job (a Failed record that submitted nothing).
    """
    with StopInFlightOnExit(runner, [trial_index]):
        try:
            record = _run_one_trial(
                runner,
                scorer,
                candidate,
                trial_index,
                objective_source,
                may_have_existing_job,
                adopt_only,
                known_evaluation,
            )
        except NothingToAdopt as exc:
            # Handled, not raised: nothing is running for the guard to stop. A job
            # that ended Failed or Stopped is recorded so its billed tokens count.
            ended = exc.fine_tune
            return (
                make_record(
                    trial_index=trial_index,
                    candidate=candidate,
                    ft_job_name=ended.job_name if ended else None,
                    status="Failed",
                    ft_status=ended.status if ended else None,
                    ft_billable_tokens=ended.billable_tokens if ended else None,
                    ft_seconds=ended.seconds if ended else None,
                    failure_reason=(
                        f"adopt: nothing was running to adopt for trial {trial_index}, and an "
                        f"adopt never submits, so the trial is re-attempted"
                    ),
                ),
                True,
            )
        return record, False


def candidate_actually_run(proposed, fine_tune):
    """What the fine-tune was really configured with, if it disagrees with `proposed`.

    An ADOPTED job may have been submitted by an earlier run with a different
    candidate. The job is authoritative. Compared as strings because the service
    reports hyperparameters as strings (the optimizer adapter coerces them back).
    """
    reported = getattr(fine_tune, "hyperparameters", None) or {}
    corrected = {}
    for name, value in proposed.items():
        if name in reported and str(reported[name]) != str(value):
            corrected[name] = reported[name]
    if not corrected:
        return proposed
    LOG.warning(
        "the job for this trial was submitted by an earlier run with %s, not the "
        "proposed %s. Recording what the job actually ran, because pairing a score "
        "with hyperparameters that did not produce it would mislead the searcher and "
        "the final report.",
        corrected,
        {k: proposed[k] for k in corrected},
    )
    return dict(proposed, **corrected)


def _run_one_trial(
    runner,
    scorer,
    candidate,
    trial_index,
    objective_source,
    may_have_existing_job=False,
    adopt_only=False,
    known_evaluation=None,
):
    """One fine-tune + evaluation pair, rolled up into a manifest record.

    Only TrialError becomes a Failed record here. NothingToAdopt (an adopt with
    nothing to adopt) and anything unexpected propagate to the caller.
    """
    try:
        outcome = runner.run_pair(
            candidate,
            trial_index,
            may_have_existing_job,
            adopt_only,
            known_evaluation=known_evaluation,
        )
    except TrialError as exc:
        # `ft_job_name` is never invented; the failure reason says what to check.
        return make_record(
            trial_index=trial_index,
            candidate=candidate,
            ft_job_name=getattr(exc, "job_name", None),
            status="Failed",
            failure_reason=str(exc),
        )

    fine_tune = outcome.fine_tune
    evaluation = outcome.evaluation
    candidate = candidate_actually_run(candidate, fine_tune)

    if getattr(outcome, "pruned", False):
        return make_record(
            trial_index=trial_index,
            candidate=candidate,
            ft_job_name=fine_tune.job_name,
            status=PRUNED_STATUS,
            ft_status=fine_tune.status,
            ft_billable_tokens=fine_tune.billable_tokens,
            ft_seconds=fine_tune.seconds,
            failure_reason="stopped early by ASHA",
            asha_rungs=outcome.asha_rungs,
        )

    objective = None
    failure_reason = fine_tune.failure_reason

    # Under "ft_loss" there is no evaluation job by design; under "eval_score" it is required.
    from_ft = objective_source == "ft_loss"
    scored_job = fine_tune.job_name if from_ft else (evaluation.job_name if evaluation else None)

    if not fine_tune.succeeded:
        # A JobResult's status is always terminal (Failed or Stopped here).
        failure_reason = failure_reason or f"fine-tune {fine_tune.status}"
    elif not from_ft and evaluation is None:
        failure_reason = failure_reason or "fine-tune completed but no evaluation was submitted"
    elif not from_ft and not evaluation.succeeded:
        failure_reason = evaluation.failure_reason or f"evaluation {evaluation.status}"
    else:
        try:
            objective = float(scorer.get_objective(scored_job))
        except Exception as exc:  # noqa: BLE001 — any read failure is a failed trial
            # Jobs succeeded but the metric is missing: a scorer configuration problem.
            failure_reason = f"objective unreadable from {scored_job}: {exc}"

    return make_record(
        trial_index=trial_index,
        candidate=candidate,
        ft_job_name=fine_tune.job_name,
        eval_job_name=evaluation.job_name if evaluation else None,
        status="Completed" if objective is not None else "Failed",
        # The jobs' own statuses, alongside the rollup.
        ft_status=fine_tune.status,
        eval_status=evaluation.status if evaluation else None,
        objective=objective,
        ft_billable_tokens=fine_tune.billable_tokens,
        eval_billable_tokens=evaluation.billable_tokens if evaluation else None,
        ft_seconds=fine_tune.seconds,
        eval_seconds=evaluation.seconds if evaluation else None,
        output_model_package_arn=fine_tune.output_model_package_arn,
        failure_reason=failure_reason,
        asha_rungs=getattr(outcome, "asha_rungs", None),
    )


def main():  # pylint: disable=too-many-statements
    """Load the approved config, build the sweep and run it to the end."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # An SDK import may already have configured the root logger at WARNING, which
    # makes basicConfig a no-op; the sweep's own progress lines must still show.
    for name in ("sweep", "sagemaker.train.hyperparameter_optimization"):
        logging.getLogger(name).setLevel(logging.INFO)
    # The approved config, at the staged path the launcher set (HPO_CONFIG_PATH).
    CONFIG_PATH = os.environ.get("HPO_CONFIG_PATH")
    if not CONFIG_PATH:
        raise NotInLaunchedJob(f"HPO_CONFIG_PATH is not set. {_REFUSAL}")
    LOADED = _config.load(CONFIG_PATH)
    _expected_sha = os.environ.get("HPO_CONFIG_SHA256")
    if not _expected_sha or LOADED.sha256 != _expected_sha:
        raise NotInLaunchedJob(
            f"the staged _config.json has sha {LOADED.sha256}, but HPO_CONFIG_SHA256 "
            f"is {_expected_sha!r}. {_REFUSAL}"
        )

    # Defaults and derived values, in memory; the file stays the approved bytes.
    CONFIG = _config.resolved(LOADED.data)

    # The Processing job's ARN, so every trial's jobs are linked back to it. Read before
    # apply_env below, because its region is the one the entrypoint exported.
    LINEAGE_SOURCE_ARN = os.environ.get("HPO_LINEAGE_SOURCE_ARN")
    if not LINEAGE_SOURCE_ARN:
        raise NotInLaunchedJob(f"HPO_LINEAGE_SOURCE_ARN is not set. {_REFUSAL}")

    # --- which endpoint the jobs go to --------------------------------------------
    # aws.endpoint_url, used verbatim as the user configured it; never compose it by
    # hand. Exported as AWS_ENDPOINT_URL_SAGEMAKER so every boto3 sagemaker client in
    # the process (trainers, evaluators, Session) routes there. Per-client
    # `endpoint_url=` is NOT a substitute. An empty value removes the service-specific
    # URL; it does not verify the effective route.
    #
    # This module imports sagemaker at the top, so the clients built at import time
    # already use the environment the entrypoint exported with the same values; this
    # call sets it again for this process. All jobs in a sweep must use the same
    # endpoint.
    ENDPOINT_URL = CONFIG["endpoint_url"]
    REGION = CONFIG["region"]
    # The job's region, as the entrypoint set it, so this process and the entrypoint
    # never disagree about where clients go.
    _config.apply_env(LOADED.data, region=LINEAGE_SOURCE_ARN.split(":")[3])

    # --- who runs the jobs ---------------------------------------------------------
    # The account is verified against the live identity before anything is submitted.
    # Inside the job, credentials are the job role's, renewed by SageMaker.
    ACCOUNT_ID = CONFIG["account_id"]

    # Human-readable label, used only to make job names legible. The real sweep id is
    # minted as `<SWEEP_LABEL>-<random>` on first run and stored beside the manifest,
    # so it is unique per sweep and stable across resumes.
    SWEEP_LABEL = CONFIG["sweep_label"]

    TECHNIQUE = CONFIG["technique"]  # sft | dpo | rlvr | rlaif_builtin | rlaif_custom_prompt
    BASE_MODEL = CONFIG["base_model"]  # SageMaker Hub model name
    TRAINING_DATASET = CONFIG["training_dataset"]  # DataSet ARN, or an S3 URI
    S3_OUTPUT_PATH = CONFIG["s3_output_path"]  # fine-tune output
    ROLE_ARN = CONFIG["role_arn"]

    # Inside the job, the entrypoint's S3-synced working copy; must exist.
    _project_dir = os.environ.get("HPO_PROJECT_DIR")
    if not _project_dir:
        raise NotInLaunchedJob(f"HPO_PROJECT_DIR is not set. {_REFUSAL}")
    PROJECT_DIR = os.path.realpath(_project_dir)
    if not os.path.isdir(PROJECT_DIR):
        raise ValueError(f"HPO_PROJECT_DIR {PROJECT_DIR!r} is not an existing directory.")

    # How many SCORED trials the sweep is aiming for. A failed trial does not count
    # against this, so infrastructure trouble cannot silently shrink the sweep.
    N_TRIALS = CONFIG["n_trials"]

    # How many trials run at once, 1 to 8. Each is a fine-tune (then an evaluation)
    # billing at the same time.
    MAX_CONCURRENT_TRIALS = CONFIG["max_concurrent_trials"]

    # Re-attempts of a failed trial (same hyperparameters) before the sweep halts.
    # Each retry bills like a new trial. Counted per launch; MAX_TRIALS caps the total.
    MAX_RETRIES_PER_TRIAL = CONFIG["max_retries_per_trial"]

    # Hard cap on attempts started across every launch of this sweep, counting
    # retries, failures, prunes and trials in flight. None means no cap. The default
    # is the worst case of every trial using every retry.
    MAX_TRIALS = CONFIG["max_trials"]

    # Where the sweep's state lives:
    #
    #   manifests/tuning/hpo/
    #     sweep_id                    the pointer that makes resume automatic
    #     sweep_<id>.jsonl            THE manifest: every trial already paid for
    #     sweep_<id>_config.json      the search space this sweep was launched with
    #     trials/tNN.json             one file per trial, derived from the manifest
    #
    # The winner is the manifest's best scored trial. Delete the manifest only to start
    # a genuinely fresh sweep; the per-trial files are regenerable from it.
    HPO_DIR = f"{PROJECT_DIR}/manifests/tuning/hpo"

    # "eval_score" = maximize the evaluation's score, two jobs per trial.
    # "ft_loss" = minimize the fine-tune's own held-out loss, one job per trial:
    # much cheaper, and a weaker signal, since training loss is not task quality.
    OBJECTIVE_SOURCE = CONFIG["objective_source"]

    # --- evaluation (eval_score mode only; all None under ft_loss) ---------------
    # Pinned for the whole sweep; only the model under test changes between trials.
    # Each trial runs one GenAIEvaluation job on its own model package, scored by the
    # evaluation criteria: the ARN of a registered criteria document. The rest of the
    # evaluation (dataset, rows, judge, role, direction and the GenAIEvaluator
    # options) is read by EvaluationSpec.from_resolved below, the same call
    # HyperparameterOptimizer.validate() makes, so both build the same evaluation.
    #
    # Every job writes under <EVAL_S3_OUTPUT_PATH>/<job name>/, where the scorer reads
    # it. The objective metric is named as it appears in the job's scores (e.g.
    # "exact_match").
    EVAL_S3_OUTPUT_PATH = CONFIG["eval_s3_output_path"]
    EVAL_OBJECTIVE_METRIC = CONFIG["eval_objective_metric"]

    # --- early stopping ---------------------------------------------------------
    # Not configurable. ON wherever asha.ASHA_METRICS names a training metric for the
    # recipe family and technique, OFF otherwise. A trial whose metric falls behind
    # earlier trials is stopped before its evaluation,
    # skipping the rest of its fine-tune and the whole evaluation. Early trials always
    # run in full. A stop the job outruns by finishing on its own bills in full. See
    # asha.py.

    # --- optional ---------------------------------------------------------------
    MLFLOW_EXPERIMENT_NAME = CONFIG["mlflow_experiment_name"]  # None = the SDK's default resolution
    PROJECT_ID = CONFIG["sagemaker_project_id"]  # an active SageMaker ProjectId, or None
    TAGS = CONFIG["tags"]  # the config's tags: extra [{"Key", "Value"}] for every job and the group
    MLFLOW_APP_ARN = CONFIG[
        "mlflow_app_arn"
    ]  # the MLflow app every trial logs to; None only for ft_loss

    # EULA acceptance. Required for Meta base models; the literal True only after the
    # user has seen and agreed to the license. None for non-Meta models.
    ACCEPT_EULA = CONFIG["accept_eula"]

    # --- technique extras (only the selected technique's are set) ---------------
    CUSTOM_REWARD_FUNCTION = CONFIG["custom_reward_function"]  # rlvr: SageMaker Hub Evaluator ARN
    REWARD_MODEL_ID = CONFIG["reward_model_id"]  # rlaif: the Bedrock judge model id
    # rlaif_builtin: "Builtin." plus the canonical preset name, as the pinned SDK reads a
    # preset only after a case-sensitive "Builtin". rlaif_custom_prompt: the ARN of a
    # prompt registered via Evaluator.create(type=REWARD_PROMPT).
    REWARD_PROMPT = CONFIG["reward_prompt"]

    # Run the Sweep

    # Routing itself was applied by apply_env in the Configuration section.
    if not ENDPOINT_URL.strip():
        LOG.info(
            "aws.endpoint_url is empty; the service-specific URL was cleared; "
            "other SDK configuration can still affect routing"
        )

    # The job role's credentials from the default chain; SageMaker renews them.
    sagemaker_session = Session(boto_session=boto3.Session(region_name=REGION))
    # Raises on the wrong account, before any spend.
    _caller_account = sagemaker_session.account_id()
    if ACCOUNT_ID and _caller_account != str(ACCOUNT_ID):
        raise ValueError(
            f"these credentials are for account {_caller_account}, but the sweep was told "
            f"to run in {ACCOUNT_ID}. Nothing has been submitted. Check the account and "
            f"role with the user before continuing."
        )

    SEARCH_SPACE = search_space.for_technique(TECHNIQUE)

    evaluation = None
    if OBJECTIVE_SOURCE == "eval_score":
        evaluation = EvaluationSpec.from_resolved(CONFIG, REGION)

    # Minted once and reused verbatim on resume; every path below derives from it.
    SWEEP_ID = resolve_sweep_id(HPO_DIR, slug=SWEEP_LABEL)
    MANIFEST_PATH = manifest_path_for(HPO_DIR, SWEEP_ID)

    # Where tuned models are registered. Unset finetune.model_package_group_name
    # (recommended) = `hpo-<sweep_id>`, one group PER SWEEP, created below before the
    # first trial. Every trial registers a package, so an existing group would gain one
    # version per trial with no undo; a name is set only to do that deliberately.
    MODEL_PACKAGE_GROUP = _config.model_package_group(LOADED.data, SWEEP_ID)
    LOG.info("tuned models will be registered into model package group %s", MODEL_PACKAGE_GROUP)

    # Get-or-create before any trial: the trainers take the group by NAME and do not
    # create it, and a resume finds it already there. Through the SDK rather than
    # boto3, so it uses the same session, retries and endpoint routing as the trainers.
    group_kwargs = {
        "model_package_group_name": MODEL_PACKAGE_GROUP,
        "model_package_group_description": f"Hyperparameter sweep {SWEEP_ID}",
    }
    if PROJECT_ID is not None:
        # A registered model version cannot carry tags; it takes its project from this group.
        group_kwargs.setdefault("tags", []).append(
            {"key": "sagemaker:project-id", "value": PROJECT_ID}
        )
    if TAGS:
        group_kwargs.setdefault("tags", []).extend(
            {"key": t["Key"], "value": t["Value"]} for t in TAGS
        )

    try:
        ModelPackageGroup.create(**group_kwargs)
        LOG.info("created model package group %s", MODEL_PACKAGE_GROUP)
    except ClientError as exc:
        # ResourceInUse is the resume case; the service has also reported an existing
        # group as ValidationException. It returns that code for a refused name or tag
        # too, so the group must be seen before the sweep registers into it.
        code = exc.response.get("Error", {}).get("Code")
        if code not in ("ResourceInUse", "ValidationException"):
            raise
        try:
            ModelPackageGroup.get(model_package_group_name=MODEL_PACKAGE_GROUP)
        except ClientError:
            # A refused name or tag, not an existing group.
            raise exc from None
        LOG.info("model package group %s already exists; registering into it", MODEL_PACKAGE_GROUP)

    manifest = Manifest(MANIFEST_PATH, trials_dir=trials_dir_for(HPO_DIR))

    def record_evaluation_in_manifest(trial_index, job_name, model_package_arn):
        """Save a new evaluation's job name in the manifest as soon as the job exists.

        The runner calls this on the trial's worker thread right after submitting, and
        the manifest is thread-safe. A relaunch finds an evaluation only through this
        record, so without it the evaluation would be paid for again.
        """
        records = [r for r in manifest.records if r.get("trial_index") == trial_index]
        if not records:
            # start_trial always writes a record before anything is submitted.
            raise LookupError(
                f"trial {trial_index} has no manifest record to attach the evaluation to"
            )
        manifest.record_evaluation_submitted(
            trial_index,
            records[-1]["candidate"],
            None,
            job_name,
            model_package_arn,
        )

    def build_runner(session):
        return TrialRunner(
            sweep_id=SWEEP_ID,
            technique=TECHNIQUE,
            base_model=BASE_MODEL,
            model_package_group=MODEL_PACKAGE_GROUP,
            training_dataset=TRAINING_DATASET,
            s3_output_path=S3_OUTPUT_PATH,
            role=ROLE_ARN,
            sagemaker_session=session,
            evaluation=evaluation,
            objective_source=OBJECTIVE_SOURCE,
            accept_eula=ACCEPT_EULA,
            custom_reward_function=CUSTOM_REWARD_FUNCTION,
            reward_model_id=REWARD_MODEL_ID,
            reward_prompt=REWARD_PROMPT,
            mlflow_experiment_name=MLFLOW_EXPERIMENT_NAME,
            mlflow_app_arn=MLFLOW_APP_ARN,
            project_id=PROJECT_ID,
            tags=TAGS,
            # Attached once the recipe family is known (below), since it picks the metric.
            asha=None,
            # Checked non-empty in the Configuration section.
            lineage_source_arn=LINEAGE_SOURCE_ARN,
            on_evaluation_submitted=record_evaluation_in_manifest,
        )

    def build_scorer(session):
        if OBJECTIVE_SOURCE == "eval_score":
            return EvalScoreScorer(
                s3_output_path=EVAL_S3_OUTPUT_PATH,
                objective_metric=EVAL_OBJECTIVE_METRIC,
                region=REGION,
                sagemaker_session=session,
            )
        return FineTuneLossScorer(RECIPE_FAMILY, TECHNIQUE, sagemaker_session=session)

    runner = build_runner(sagemaker_session)

    # Before anything is submitted: cut each range to this model's recipe limits, then
    # prove every tuned knob is real (an override the recipe does not recognise is
    # silently DROPPED).
    SEARCH_SPACE = runner.clamp_search_space(SEARCH_SPACE)

    # The trainer behind the recipe, read off the trainer the clamp just built. It
    # decides which knobs exist, which metric early stopping polls and which one
    # ft_loss ranks by.
    RECIPE_FAMILY = runner.recipe_family
    LOG.info("%s's %s recipe runs on the %s trainer", BASE_MODEL, TECHNIQUE, RECIPE_FAMILY)
    SEARCH_SPACE = search_space.for_recipe(SEARCH_SPACE, RECIPE_FAMILY)
    SEARCH_SPACE = runner.validate_search_space(SEARCH_SPACE)

    ASHA_METRIC = asha_metric_for(RECIPE_FAMILY, TECHNIQUE)
    if ASHA_METRIC is None:
        asha = AshaController(AshaConfig(enabled=False))
        LOG.warning(
            "early stopping is off: %s fine-tunes on the %s trainer log no metric "
            "it can read, so every trial runs in full",
            TECHNIQUE,
            RECIPE_FAMILY,
        )
    else:
        asha = AshaController(AshaConfig(metric_name=ASHA_METRIC[0], minimize=ASHA_METRIC[1]))
        LOG.info(
            "early stopping polls %s (%s)",
            ASHA_METRIC[0],
            "minimized" if ASHA_METRIC[1] else "maximized",
        )
    # Rebuild rung history on resume so new trials are measured against prior ones.
    asha.seed_from_manifest(manifest.records)
    runner.asha = asha

    # Likewise the evaluation: trial 1's job document is built offline, so a value the
    # SDK rejects fails now rather than after the first fine-tune has billed.
    runner.validate_evaluation()

    scorer = build_scorer(sagemaker_session)
    # eval_score: pinned config (evaluation.maximize). ft_loss: from the metric itself (SFT
    # reports a loss; DPO and the RL techniques report rewards). Building the ft_loss
    # scorer refuses a recipe whose fine-tunes log nothing to rank by.
    MAXIMIZE = evaluation.maximize if evaluation is not None else scorer.maximize
    LOG.info("objective %s: %s", OBJECTIVE_SOURCE, "maximizing" if MAXIMIZE else "minimizing")

    optimizer = OptimizerAdapter(SEARCH_SPACE, maximize=MAXIMIZE)

    # What this sweep searched, kept as-is on resume; a resume whose resume-critical
    # settings changed is refused here, before run_sweep submits anything. Written here
    # because MAXIMIZE is only known now.
    write_sweep_config(
        config_path_for(HPO_DIR, SWEEP_ID),
        frozen_config(
            LOADED.data,
            dict(
                CONFIG,
                sweep_id=SWEEP_ID,
                search_space=SEARCH_SPACE,
                maximize=MAXIMIZE,
                recipe_family=RECIPE_FAMILY,
                # RESOLVED metric, for reports (eval_objective_metric is what resumes
                # compare).
                objective_metric=(
                    evaluation.objective_metric if evaluation is not None else scorer.metric_name
                ),
            ),
        ),
    )

    run_sweep(
        manifest=manifest,
        optimizer=optimizer,
        runner=runner,
        scorer=scorer,
        n_trials=N_TRIALS,
        objective_source=OBJECTIVE_SOURCE,
        max_concurrent_trials=MAX_CONCURRENT_TRIALS,
        max_trials=MAX_TRIALS,
        max_retries_per_trial=MAX_RETRIES_PER_TRIAL,
    )

    # Report

    print(final_report(manifest, N_TRIALS, maximize=MAXIMIZE, evaluation=evaluation))


if __name__ == "__main__":
    main()
