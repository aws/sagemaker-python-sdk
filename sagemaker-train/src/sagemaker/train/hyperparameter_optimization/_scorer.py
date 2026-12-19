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
"""Read the one number the sweep optimizes for a trial.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Objective Scorer

# Reads the one number the sweep optimizes, via `get_objective(handle) -> float`:
#
#   * eval_score: the GenAIEvaluation job's scores, which it writes to
#     S3 and the SDK's `scores()` reads; no API field returns them.
#   * ft_loss (cheap mode): the fine-tune job's own last reading of its loss or
#     reward metric (FT_METRICS), scraped from its
#     CloudWatch log (serverless jobs have no AlgorithmSpecification, so no
#     MetricDefinitions regex can be registered).
#
# Neither number is returned by a Describe API, which is why both are read from
# the job's outputs (S3 or CloudWatch Logs).

# Imports

import logging
import math
import re

from sagemaker.train.evaluate import GenAIEvaluationExecution

LOG = logging.getLogger(__name__)

#: What the fine-tune prints, per recipe family (trial_runner.RECIPE_FAMILIES) and
#: technique, and which way is better. SFT's is a loss (minimize); DPO's and the
#: RL techniques' are REWARDS (maximize). A pair missing here is refused: Nova
#: DPO prints only its loss to the log, not its margin.
#:
#: Only LLMFT SFT's loss is held out. verl's SFT recipes never validate, and Nova's
#: SFT logs no validation loss, so for those the objective is the TRAINING loss,
#: which keeps falling with more epochs; a sweep over max_epochs leans long.
#:
#: NOTE for LLMFT SFT: the log prints `eval_total_loss`; `val_eval_total_loss` is
#: the MLflow name and is not in the log.
FT_METRICS = {
    ("llmft", "sft"): ("eval_total_loss", "minimize"),
    ("llmft", "dpo"): ("rewards/margins", "maximize"),
    ("verl", "sft"): ("train/loss", "minimize"),
    ("nova", "sft"): ("reduced_train_loss", "minimize"),
    ("verl", "dpo"): ("dpo/reward_margin", "maximize"),
    ("verl", "rlvr"): ("critic/rewards/mean", "maximize"),
    ("verl", "rlaif_builtin"): ("critic/rewards/mean", "maximize"),
    ("verl", "rlaif_custom_prompt"): ("critic/rewards/mean", "maximize"),
    ("nova", "rlvr"): ("critic/rewards/mean", "maximize"),
}


def ft_metric_for(family, technique):
    """``(metric_name, minimize)`` for a recipe family and technique.

    Raises for a pair with no usable log metric.
    """
    if (family, technique) not in FT_METRICS:
        raise ValueError(
            f"ft_loss is not available for {technique} on a {family} recipe. Use "
            f"objective.source eval_score."
        )
    metric, direction = FT_METRICS[(family, technique)]
    return metric, direction == "minimize"


# Errors and Number Checks


class ObjectiveNotFound(RuntimeError):
    """The jobs succeeded but the number is not where it was expected.

    A wiring problem, not a bad candidate; the message names what was available.
    """


def _is_number(value):
    # json.loads turns NaN and Infinity into floats; either would be recorded as
    # a Completed objective and break the leaderboard's sort. An int too large
    # for a float is rejected too, since callers convert with float().
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Evaluation Score


class EvalScoreScorer:
    """Reads the objective from a GenAIEvaluation job's scores in S3.

    Takes the evaluation job name the manifest records, so it also works on a
    resumed sweep.
    """

    def __init__(self, s3_output_path, objective_metric, region, sagemaker_session=None):
        if not objective_metric:
            raise ValueError("EvalScoreScorer needs objective_metric, the score the sweep ranks on")
        #: The evaluations' shared output prefix; each job writes under <prefix>/<job name>/.
        self.s3_output_path = s3_output_path
        self.objective_metric = objective_metric
        self.region = region
        self.sagemaker_session = sagemaker_session

    def get_objective(self, eval_job_name):
        """Return the evaluation job's objective metric as a float."""
        execution = self.load_execution(eval_job_name)
        # Described here rather than trusted from the caller: a handle built from a
        # name carries no status, and scores() refuses a job not seen Completed.
        execution.refresh()
        if execution.job_status != "Completed" or execution.failure_reason:
            reason = execution.failure_reason
            raise ObjectiveNotFound(
                f"evaluation {eval_job_name} is {execution.job_status}"
                f"{' (' + str(reason) + ')' if reason else ''}; there is no objective to read."
            )
        try:
            scores = execution.scores()
        except (ValueError, FileNotFoundError) as exc:
            raise ObjectiveNotFound(
                f"evaluation {eval_job_name} completed but its scores could not be read: {exc}"
            ) from exc
        return self.objective_from(scores, source=f"evaluation {eval_job_name}")

    def load_execution(self, eval_job_name):
        """An SDK handle on one evaluation job, reading through this session's client."""
        client = getattr(self.sagemaker_session, "sagemaker_client", None)
        if client is None:
            raise ObjectiveNotFound(
                "this SageMaker session has no client, so the evaluation cannot be read"
            )
        return GenAIEvaluationExecution(
            job_name=eval_job_name,
            region=self.region,
            client=client,
            boto_session=getattr(self.sagemaker_session, "boto_session", None),
            # refresh() never sets the output path, and scores() reads only under
            # the job-scoped prefix the evaluation wrote to.
            s3_output_path=scope_to_job(self.s3_output_path, eval_job_name),
        )

    def objective_from(self, scores, source="scores"):
        """The objective_metric value out of a job's flattened scores."""
        metric = self.objective_metric
        if metric not in scores:
            raise ObjectiveNotFound(
                f"{source} reports no metric {metric!r}. Available: {sorted(scores)[:40]}. "
                f"Set objective.eval.objective_metric to one of them."
            )
        # A bare name holds the first task's value when several tasks report it (the
        # SDK's flattening), and <task>_<metric> picks one task. Flattened names cannot
        # tell a task's copy from a longer metric name, so no cross-task check is made.
        value = scores[metric]
        if not _is_number(value):
            raise ObjectiveNotFound(
                f"{source} reports {metric!r} = {value!r}, which is not a number."
            )
        LOG.info("objective from %s[%s] = %s", source, metric, value)
        return float(value)


# Fine-Tune Loss


class FineTuneLossScorer:
    """Reads the fine-tune job's own last reading of its metric from its CloudWatch log.

    Cheap mode: one job per trial instead of two, but a weaker signal (fit to the
    training run, not downstream quality).

    LLMFT SFT's loss is held out: the container splits the train channel using
    ``train_val_split_ratio`` and a fixed ``train_val_split_seed``, which keeps
    objectives comparable across trials. The reward metrics are training-side.
    """

    #: The value follows `=` in LLMFT's tqdm postfix (`eval_total_loss=1.01`) and
    #: `:` in verl's step lines (`dpo/reward_margin:0.45`), bounded by a comma,
    #: space or end of field. `-?` is required: reward metrics are legitimately
    #: negative and maximized, so dropping the sign inverts ranking.
    _VALUE = r"(-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)"

    #: Left boundary so the name does not match inside a longer token
    #: (`eval_total_loss` inside `val_eval_total_loss`, `rewards/margins` inside
    #: `critic/rewards/margins`, hence `/` alongside `\w`). The `[=:]` separator
    #: right after the name serves as the trailing boundary.
    _NAME_START = r"(?<![\w/])"

    LOG_GROUP = "/aws/sagemaker/TrainingJobs"

    def __init__(self, family, technique, sagemaker_session=None):
        self.technique = technique
        self.metric_name, self.minimize = ft_metric_for(family, technique)
        #: Read by the sweep script so a reward metric is maximized.
        self.maximize = not self.minimize
        if sagemaker_session is None:
            from sagemaker.core.helper.session_helper import Session

            sagemaker_session = Session()
        boto_session = sagemaker_session.boto_session
        # Not the SDK's `sagemaker.core.utils.logs` handlers: those only read
        # forward, stop at the first (possibly mid-stream) empty page, and ignore
        # this sweep's session.
        self.logs = boto_session.client("logs")

    #: A stop on sheer volume, so a pathological log cannot read forever.
    MAX_LOG_PAGES = 1000

    def _job_log_streams(self, ft_job_name):
        """Names of this job's own log streams, one per host.

        The prefix ends in ``/`` (streams are ``<job-name>/algo-<n>-<timestamp>``)
        so ``trial-1`` does not match ``trial-12``'s streams.
        """
        stream_names, page_token, pages = [], None, 0
        while pages < self.MAX_LOG_PAGES:
            request = {
                "logGroupName": self.LOG_GROUP,
                "logStreamNamePrefix": f"{ft_job_name}/",
            }
            if page_token:
                request["nextToken"] = page_token
            response = self.logs.describe_log_streams(**request)
            pages += 1
            stream_names.extend(s["logStreamName"] for s in response.get("logStreams", []))
            # Absent or unchanged token ends it, as in `_list`.
            next_page_token = response.get("nextToken")
            if not next_page_token or next_page_token == page_token:
                return stream_names
            page_token = next_page_token
        raise ObjectiveNotFound(
            f"listing {ft_job_name}'s log streams did not finish within "
            f"{self.MAX_LOG_PAGES} pages, so a host's readings may not have been seen."
        )

    def _newest_metric_reading(self, ft_job_name, stream_name, pattern):
        """``(timestamp, value)`` of the newest line in one stream with a reading, or None.

        Reads backwards from the end, since the objective is the LAST reading.
        Empty pages occur mid-stream, and the token is always present; the stream's
        start is where ``nextBackwardToken`` comes back unchanged. Pages are capped.
        """
        backward_token, pages = None, 0
        while pages < self.MAX_LOG_PAGES:
            request = {
                "logGroupName": self.LOG_GROUP,
                "logStreamName": stream_name,
                "startFromHead": False,
            }
            if backward_token:
                request["nextToken"] = backward_token
            response = self.logs.get_log_events(**request)
            pages += 1
            # Events within a page are oldest-first, so walk the page backwards too.
            for event in reversed(response.get("events", [])):
                matched_values = pattern.findall(event.get("message", ""))
                if matched_values:
                    return event["timestamp"], float(matched_values[-1])

            next_backward_token = response.get("nextBackwardToken")
            if not next_backward_token or next_backward_token == backward_token:
                return None
            backward_token = next_backward_token

        # Refused, not "no reading": another host's older, mid-training reading
        # would otherwise win.
        raise ObjectiveNotFound(
            f"read {self.MAX_LOG_PAGES} pages back from the end of {ft_job_name}'s log "
            f"stream {stream_name} without finding {self.metric_name!r}, so its newest "
            f"reading, if there is one, was not seen. Read the log directly, or use "
            f"eval_score rather than ft_loss for a job this verbose."
        )

    def get_objective(self, ft_job_name):
        """The LAST reported value of the metric for this job.

        Only the final entry describes the fully trained model.
        """
        pattern = re.compile(
            self._NAME_START + re.escape(self.metric_name) + r"\s*[=:]\s*" + self._VALUE
        )
        stream_names = self._job_log_streams(ft_job_name)
        if not stream_names:
            raise ObjectiveNotFound(
                f"fine-tune job {ft_job_name} has no log stream in {self.LOG_GROUP}. "
                f"Either the job never started, or its logs went to another group."
            )
        readings = []
        for stream_name in stream_names:
            reading = self._newest_metric_reading(ft_job_name, stream_name, pattern)
            if reading is not None:
                readings.append((reading, stream_name))
        if not readings:
            raise ObjectiveNotFound(
                f"no log line for fine-tune job {ft_job_name} has a numeric "
                f"{self.metric_name!r} reading. Either the job never reached its "
                f"evaluation stage, or the container stopped emitting that metric — read "
                f"the job log before changing the metric name."
            )
        # Newest across hosts describes the finished model.
        (_, value), stream_name = max(readings, key=lambda item: item[0][0])
        LOG.info(
            "objective from %s log: %s = %s (newest reading, stream %s)",
            ft_job_name,
            self.metric_name,
            value,
            stream_name,
        )
        self._sanity_check(value)
        return value

    def _sanity_check(self, value):
        """Flag values that mean the run was broken rather than merely bad.

        Loss only (cross-entropy heuristics do not apply to rewards). Warns rather
        than raises so the paid-for trial is still ranked.
        """
        if not self.minimize:
            return
        if value <= 0.0:
            LOG.warning(
                "loss %s is <= 0, which should be impossible for a cross-entropy. "
                "Suspect the wrong metric name, or a parse error.",
                value,
            )
        elif value > 20.0:
            LOG.warning("loss %s is very large; the run probably diverged.", value)


# Helpers


def scope_to_job(s3_output_path, eval_job_name):
    """Narrow the sweep's shared output prefix to one evaluation's own subtree.

    Every trial writes under the shared path as ``<s3_output_path>/<job_name>/``;
    without narrowing, another trial's results could be picked.
    """
    base = s3_output_path.rstrip("/")
    if not eval_job_name:
        return base + "/"
    if base.rsplit("/", 1)[-1] == eval_job_name:
        return base + "/"
    return f"{base}/{eval_job_name}/"
