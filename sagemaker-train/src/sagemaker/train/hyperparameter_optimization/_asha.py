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
"""Early stopping (ASHA) for the sweep's fine-tunes.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Early Stopping (ASHA)

# Successive halving for the sweep: watch a fine-tune's loss curve while it runs,
# and stop a trial that is clearly losing before it finishes.
#
# ON for every recipe ASHA_METRICS names a metric for, because both service
# behaviours it depends on hold there:
#
#   1. StopTrainingJob DOES stop a serverless fine-tune mid-run (accepted while
#      Training; the job then goes Stopping -> Stopped).
#   2. Metrics DO reach MLflow during the run, step-wise while Training, but the
#      key differs per recipe family and technique (see ASHA_METRICS).
#
# A stopped job is billed for the training it actually did. Pruning mid-fine-tune
# also skips the trial's ENTIRE evaluation, the expensive half of a trial.
#
# Caveat: the decision uses a TRAINING signal (SFT's loss, DPO's reward margin, RL's
# mean reward) while the objective is the downstream evaluation score, so pruning
# trades a little accuracy for a lot of money. This is also why the rung thresholds
# are conservative.
#
# No metrics are visible for the first minutes of Training, so a rung is minutes
# away and the poller returning "nothing yet" early on is normal, not a fault.
#
# KNOWN LIMITATION: the fixed rungs (25, 75, 150 steps) do not fit every dataset.
# On a small dataset, where one epoch is under 25 optimizer steps:
#
#   * a max_epochs=1 trial never reaches rung 25, so there is nothing to act on
#     (see the info log at the end of `supervise`);
#   * rungs 75 and 150 are unreachable by ANY candidate if max_epochs worth of
#     steps is under 75;
#   * a whole fine-tune can finish in minutes, against a minutes-coarse
#     observation loop (MLflow lag plus `poll_seconds`). A stop decided at rung 25
#     can be accepted and then overtaken: the job finishes and bills in full.
#
# So early stopping pays on long fine-tunes. TrialRunner._watch_fine_tune scores a
# trial that billed in full rather than discarding it, so a late stop costs nothing extra.
#
# NOT syne-tune's ASHA baseline (which expects results reported through its tuner):
# this one reads the MLflow history through the SDK (get_metric_history) and calls
# StopTrainingJob. The searcher stays single-fidelity TPE either way.

# Imports

import logging
import math
import threading
import time

from sagemaker.core.resources import TrainingJob

from sagemaker.train.hyperparameter_optimization._manifest import (
    PRUNED_STATUS,
)  # noqa: F401 — re-exported for callers of this module

LOG = logging.getLogger(__name__)

# Configuration

#: The MLflow metric ASHA polls per recipe family (trial_runner.RECIPE_FAMILIES)
#: and technique, and whether lower is better. Each is logged every step.
#:
#: LLMFT SFT: `total_loss`, minimized (training loss).
#:
#: LLMFT DPO: `rewards/margins`, MAXIMIZED. LLMFT's DPO logs NO `total_loss`; it
#: logs loss_per_batch, preference_loss_per_batch, rewards/margins,
#: rewards/chosen, rewards/rejected and acc_per_batch. A wider chosen-vs-rejected
#: margin is a better trial.
#:
#: verl SFT: `train/loss`, minimized. verl writes no `total_loss`.
#:
#: verl DPO: `dpo/reward_margin`, MAXIMIZED; verl's name for the same margin.
#:
#: verl RLVR and RLAIF: `critic/rewards/mean`, MAXIMIZED. RL fine-tunes optimize a
#: reward, not a loss, so a higher mean reward is a better trial; minimizing it
#: would prune the strongest candidates.
#:
#: Nova SFT: `reduced_train_loss`, minimized. Nova DPO: `train_rewards_margins`,
#: MAXIMIZED. Nova RLVR trains on verl and logs verl's `critic/rewards/mean`.
#:
#: These are MLflow names, which can differ from the CloudWatch log names in
#: scorer.FT_METRICS: LLMFT SFT's log prints `eval_total_loss` (a held-out loss,
#: not an MLflow key), while ASHA reads the step-wise training `total_loss`.
ASHA_METRICS = {
    ("llmft", "sft"): ("total_loss", True),
    ("llmft", "dpo"): ("rewards/margins", False),
    ("verl", "sft"): ("train/loss", True),
    ("verl", "dpo"): ("dpo/reward_margin", False),
    ("verl", "rlvr"): ("critic/rewards/mean", False),
    ("verl", "rlaif_builtin"): ("critic/rewards/mean", False),
    ("verl", "rlaif_custom_prompt"): ("critic/rewards/mean", False),
    ("nova", "sft"): ("reduced_train_loss", True),
    ("nova", "dpo"): ("train_rewards_margins", False),
    ("nova", "rlvr"): ("critic/rewards/mean", False),
}


def asha_metric_for(family, technique):
    """``(metric_name, minimize)`` ASHA should poll, or None when there is none.

    None means early stopping has no metric to read for this recipe, so the
    caller turns it off rather than wait on a name that never arrives.
    """
    return ASHA_METRICS.get((family, technique))


class AshaConfig:
    """When to look, and how harsh to be.

    ``rungs`` are training-step counts at which a decision is made. At each rung a
    trial is kept only if its loss is in the best ``1 / eta`` of what previous
    trials recorded at that rung (``eta = 3`` keeps the top third).

    ``min_history``: with fewer prior readings at a rung, every trial is kept, so
    early trials are not pruned against an empty history. See
    :meth:`AshaController.threshold` for the second guard.
    """

    def __init__(
        self,
        enabled=True,
        rungs=(25, 75, 150),
        eta=3,
        min_history=3,
        poll_seconds=60,
        metric_name="total_loss",
        minimize=True,
        max_wait_per_rung_seconds=1800,
    ):
        self.enabled = enabled is True
        self.rungs = tuple(sorted(rungs))
        self.eta = eta
        self.min_history = min_history
        self.poll_seconds = poll_seconds
        self.metric_name = metric_name
        self.minimize = minimize
        #: How long to wait for a single rung's reading before giving up on
        #: supervision, so a misconfigured metric name cannot silently disable
        #: early stopping forever. Generous: first readings appear minutes into
        #: training. None waits indefinitely; 0 does not wait at all.
        self.max_wait_per_rung_seconds = max_wait_per_rung_seconds

    def __repr__(self):
        """Return the config's fields, for logs."""
        return (
            f"AshaConfig(enabled={self.enabled}, rungs={self.rungs}, eta={self.eta}, "
            f"min_history={self.min_history}, metric_name={self.metric_name!r}, "
            f"minimize={self.minimize})"
        )


# MLflow Polling


class MlflowLossPoller:
    """Reads a running fine-tune's metric curve out of MLflow through the SDK.

    ``sagemaker.train.get_metric_history`` resolves the tracking server and the run
    from the training job itself and
    imports mlflow lazily, so a missing mlflow surfaces as ImportError on the poll.
    """

    def __init__(self, metric_name="total_loss"):
        self.metric_name = metric_name

    def history(self, job_name):
        """``[(step, value), ...]`` for the metric, oldest first.

        The SDK reports a job without an MLflow run and a run without the metric as
        ValueError. The two are "nothing yet" here, so they become MetricsUnavailable.
        The empty alias map keeps the metric name exact: ASHA_METRICS holds MLflow keys.
        """
        from sagemaker.train.common_utils.metrics_visualizer import get_metric_history

        try:
            history = get_metric_history(job_name, metrics=[self.metric_name], aliases={})
        except ValueError as exc:
            raise MetricsUnavailable(str(exc)) from exc
        return sorted((int(point.step), float(point.value)) for point in history[self.metric_name])

    def latest_at_or_after(self, job_name, step):
        """The first reading at or past ``step``, or None if it has not happened."""
        for recorded_step, value in self.history(job_name):
            if recorded_step >= step:
                return recorded_step, value
        return None


class MetricsUnavailable(RuntimeError):
    """MLflow has nothing for this job yet.

    Never fatal: a trial whose curve cannot be read is kept, because stopping a
    paid job on the strength of a failed read would be the worse mistake.
    """


# Whose Readings Count


def readings_are_usable(record):
    """Whether a trial's rung readings belong in the early-stopping baseline.

    Shared by the live and resume paths so they cannot drift apart.

    Qualified by the FINE-TUNE's outcome, not the trial rollup: a trial whose
    evaluation failed still has a good loss curve. Stopped fine-tunes count (their
    readings are real, and pruned trials are the usual case). A failed fine-tune
    or one with no status does not: infrastructure trouble must not set the bar.
    """
    if record.get("status") == PRUNED_STATUS:
        return True
    ft_status = record.get("ft_status")
    if ft_status is None:
        # Older manifests lack ft_status; fall back to the trial rollup.
        return record.get("status") == "Completed"
    return ft_status in ("Completed", "Stopped")


# The Controller


class AshaController:
    """Decides whether a running trial should be stopped.

    Holds the rung history — what previous trials' losses were at each rung — and
    compares the trial in flight against it.
    """

    def __init__(self, config=None, poller=None, stopper=None):
        self.config = config or AshaConfig()
        self.poller = poller or MlflowLossPoller(metric_name=self.config.metric_name)
        #: Injectable so the stop path is testable without an account.
        self.stopper = stopper or stop_training_job
        #: rung step -> list of losses recorded by earlier trials
        self.rung_history = {rung: [] for rung in self.config.rungs}
        #: Trials supervise on worker threads while the main thread commits.
        self._history_lock = threading.Lock()

    def seed_from_manifest(self, records):
        """Rebuild rung history from trials this sweep has already run.

        Without this the first trial after a resume would be kept regardless.
        Records carry their readings under ``asha_rungs``; which records qualify is
        :func:`readings_are_usable`'s decision.

        Goes through :meth:`record_rung` so a resume refuses a NaN exactly as the
        live path does (`json` round-trips a bare `NaN`, and one in the baseline
        disables pruning).
        """
        for record in records:
            if not readings_are_usable(record):
                continue
            for rung, value in (record.get("asha_rungs") or {}).items():
                if value is not None:
                    self.record_rung(int(rung), value)

    def threshold(self, rung):
        """The loss a trial must beat at ``rung``, or None if nothing to compare.

        The cutoff is the ``1/eta`` quantile of previous readings. Two guards:

        * ``min_history``: enough readings to compare against.
        * the fraction must admit more than ONE reading. A third of three is one,
          making the cutoff the best loss ever recorded, which would prune almost
          every trial on three samples of a proxy (training-time) metric.
        """
        with self._history_lock:
            history = sorted(self.rung_history.get(rung, []))
        if len(history) < self.config.min_history:
            return None
        # Floor division: exactly "a third of the readings".
        keep = len(history) // self.config.eta
        if keep < 2:
            return None
        if not self.config.minimize:
            history = sorted(history, reverse=True)
        return history[keep - 1]

    def should_stop(self, rung, value):
        """Whether a trial reading ``value`` at ``rung`` has lost its place."""
        cutoff = self.threshold(rung)
        if cutoff is None:
            return False
        return value > cutoff if self.config.minimize else value < cutoff

    def record_rung(self, rung, value):
        """Add one reading to the baseline, unless it would poison the cutoff.

        A non-finite reading is refused: every comparison against a NaN cutoff is
        False, so one NaN here would turn pruning off for the REST of the sweep.
        The reporting trial still runs to completion (`should_stop` never treats a
        non-finite value as divergence). On resume this is the second line of
        defence; `supervise` already keeps NaN out of `asha_rungs`.
        """
        if rung not in self.rung_history:
            return
        reading = float(value)
        if not math.isfinite(reading):
            LOG.warning(
                "rung %d reported a non-finite reading (%s); it is not being recorded, "
                "because a NaN in the baseline would disable pruning for this sweep",
                rung,
                reading,
            )
            return
        with self._history_lock:
            self.rung_history[rung].append(reading)

    def commit_rungs(self, readings):
        """Add a FINISHED trial's readings to the baseline.

        Separate from :meth:`supervise` because a trial's outcome is known only
        afterwards; the caller commits only for completed or pruned trials, so an
        infrastructure failure never sets the bar (matching
        :meth:`seed_from_manifest`).
        """
        for rung, value in (readings or {}).items():
            if value is not None:
                self.record_rung(int(rung), value)

    def supervise(self, job_name, is_running, has_started=None):
        """Watch a running fine-tune, returning its rung readings and a verdict.

        ``is_running`` is a caller-owned callable; the controller never decides
        for itself when a job has finished. ``has_started``, also caller-owned,
        reports whether the job is past instance provisioning and data download;
        the first rung's budget starts only then. None starts it immediately.

        Returns ``(pruned, readings)``. ``pruned`` is True only when the job was
        actually asked to stop.
        """
        if not self.config.enabled:
            return False, {}

        readings = {}
        remaining = list(self.config.rungs)
        #: Steps already credited to a rung, so one reading cannot stand for two.
        consumed_steps = set()
        budget = self.config.max_wait_per_rung_seconds
        # Provisioning can outlast a rung's budget on a large model or a scarce
        # instance type, which would give up on early stopping before step one.
        started = has_started is None
        # Wall-clock, so a tiny poll interval cannot make the budget unreachable
        # and `budget=0` means "do not wait".
        deadline = None if budget is None or not started else time.monotonic() + budget
        while remaining and is_running():
            if not started:
                if not has_started():
                    time.sleep(self.config.poll_seconds)
                    continue
                started = True
                deadline = None if budget is None else time.monotonic() + budget
            rung = remaining[0]
            if deadline is not None and time.monotonic() >= deadline:
                LOG.warning(
                    "%s: gave up waiting for a %r reading at rung %d after %.0fs. Early "
                    "stopping is doing nothing for this trial — check that %r is the "
                    "metric the container actually emits.",
                    job_name,
                    self.config.metric_name,
                    rung,
                    budget,
                    self.config.metric_name,
                )
                return False, readings
            try:
                reading = self.poller.latest_at_or_after(job_name, rung)
            except MetricsUnavailable as exc:
                LOG.info("%s: no MLflow reading yet (%s)", job_name, exc)
                reading = None
            except ImportError as exc:
                # Permanent (the lazy import fails on every poll), so give up now
                # rather than burn the per-rung budget. Not raised: that would halt
                # the paid-for sweep over an OPTIONAL dependency.
                LOG.error(
                    "%s: early stopping needs mlflow and it cannot be imported (%s), so "
                    "the job's environment is missing it. Supervision is off for this "
                    "trial, which runs in full.",
                    job_name,
                    exc,
                )
                return False, readings
            except Exception as exc:  # noqa: BLE001 — a read failure must not prune
                # Retried, so one network blip does not disable early stopping for
                # the trial; the per-rung deadline still bounds a persistent failure.
                LOG.warning("%s: could not read the loss curve (%s); will retry", job_name, exc)
                reading = None

            if reading is None:
                time.sleep(self.config.poll_seconds)
                continue

            step, value = reading
            if step in consumed_steps:
                # One reading must not stand for two rungs: with coarse metric
                # emission a reading at step 100 satisfies both 25 and 75, and
                # recording it twice would bias pruning. Step 75 is already past, so
                # the rung is dropped rather than waited on.
                LOG.info(
                    "%s: rung %d is already covered by the reading at step %d, so it "
                    "is skipped — the metric is coarser than the rung spacing",
                    job_name,
                    rung,
                    step,
                )
                remaining.pop(0)
                # Skipping is progress, so the next rung starts on a full budget.
                deadline = None if budget is None else time.monotonic() + budget
                continue

            consumed_steps.add(step)
            if math.isfinite(value):
                readings[rung] = value
            else:
                # Not recorded: these readings go to the manifest, and `json.dumps`
                # writes a bare `NaN` that non-Python readers reject. The step still
                # counts as consumed so a later rung does not reuse it.
                LOG.warning(
                    "%s: rung %d reading at step %d is %s, which is not a number — " "not recorded",
                    job_name,
                    rung,
                    step,
                    value,
                )
            remaining.pop(0)
            # Each rung gets its own budget; a slow first rung must not starve
            # the ones that follow.
            deadline = None if budget is None else time.monotonic() + budget
            LOG.info("%s: rung %d reading %s at step %d", job_name, rung, value, step)

            if self.should_stop(rung, value):
                cutoff = self.threshold(rung)
                LOG.info(
                    "%s: stopping at rung %d: %s %s is worse than the cutoff %s (%s)",
                    job_name,
                    rung,
                    self.config.metric_name,
                    value,
                    cutoff,
                    "lower is better" if self.config.minimize else "higher is better",
                )
                stopped = self.stopper(job_name)
                if stopped:
                    return True, readings
                # The stop did not take, so the job is still billing. Recording it
                # as pruned would discard an objective already paid for in full.
                LOG.warning(
                    "%s: the stop did not take; letting the trial run to completion so it "
                    "is still scored",
                    job_name,
                )
                return False, readings

        if remaining and not readings:
            # The job finished before the FIRST rung, so early stopping never had
            # a reading. Logged because the deadline does not fire here and it is
            # otherwise invisible. With rungs (25, 75, 150) and an epoch under 25
            # steps, every max_epochs=1 trial lands here.
            LOG.info(
                "%s: finished before rung %d (rungs are optimizer-step counts), so "
                "early stopping had nothing to act on and the trial ran in full.",
                job_name,
                remaining[0],
            )

        return False, readings


def stop_training_job(job_name):
    """Ask SageMaker to stop a training job. True if the call was ACCEPTED.

    Accepted is not stopped: a job near the end of its run can finish normally
    and bill in full. TrialRunner._watch_fine_tune reconciles against the actual
    terminal status and scores a pruned trial whose job completed anyway.

    Failures are logged, not raised: a refused stop just means the trial runs
    to completion, as with ASHA off.
    """
    try:
        TrainingJob.get(training_job_name=job_name).stop()
        return True
    except Exception as exc:  # noqa: BLE001 — see the docstring
        LOG.warning("could not stop training job %s: %s", job_name, exc)
        return False
