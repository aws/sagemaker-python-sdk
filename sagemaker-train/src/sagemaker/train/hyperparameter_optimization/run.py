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
"""``HyperparameterOptimizationRun``: one sweep's Processing job and its manifests.

Reports where a sweep stands, from its Processing job and the manifests it syncs
to S3. Reading never waits, polls or writes; only :meth:`stop` changes anything.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter

from sagemaker.train.hyperparameter_optimization import _config
from sagemaker.train.hyperparameter_optimization._experimental import SINCE
from sagemaker.train.hyperparameter_optimization._manifest import STARTED_STATUS, Manifest

logger = logging.getLogger(__name__)

#: How many of the newest hpo-sweep jobs to look through for a project's.
MAX_JOBS_SEARCHED = 50
#: Every sweep job's name starts with this; the searches below rely on it.
SWEEP_JOB_PREFIX = "hpo-sweep"


def find_sweep_job(boto_session, region: str, manifest_prefix: str, job_name: Optional[str] = None):
    """The named job, or the newest hpo-sweep job writing to this project's prefix."""
    from sagemaker.core.resources import ProcessingJob

    if job_name:
        return ProcessingJob.get(processing_job_name=job_name, session=boto_session, region=region)
    jobs = ProcessingJob.get_all(
        name_contains=SWEEP_JOB_PREFIX,
        sort_by="CreationTime",
        sort_order="Descending",
        session=boto_session,
        region=region,
    )
    for searched, job in enumerate(jobs, start=1):
        # Each item is already fully described, environment included.
        environment = job.environment if isinstance(job.environment, dict) else {}
        if environment.get("HPO_MANIFEST_S3_PREFIX") == manifest_prefix:
            return job
        if searched >= MAX_JOBS_SEARCHED:
            break
    return None


def read_object(uri: str, session, raw: bool = False):
    """An S3 object's text (or bytes if ``raw``), or None if it does not exist yet."""
    from sagemaker.core.s3 import S3Downloader

    try:
        if raw:
            return S3Downloader.read_bytes(uri, sagemaker_session=session)
        return S3Downloader.read_file(uri, sagemaker_session=session)
    # A missing object means "not written yet"; anything else is raised.
    except Exception as exc:  # pylint: disable=broad-except
        code = (getattr(exc, "response", None) or {}).get("Error", {}).get("Code")
        if code in ("NoSuchKey", "404"):
            return None
        raise


def launched_target(job_environment: Dict[str, str], session) -> Optional[int]:
    """budget.n_trials of the config this job was launched with, or None if unknown.

    The frozen n_trials is the first launch's; a relaunch with a higher target
    stages new bytes, so the job's staged copy is the current target. Trusted only
    when it hashes to the sha the job was launched with.
    """
    uri = job_environment.get("HPO_CONFIG_S3_URI")
    expected = job_environment.get("HPO_CONFIG_SHA256")
    if not uri or not expected:
        return None
    try:
        raw = read_object(uri, session, raw=True)
    # Unreadable reads as an unknown target.
    except Exception:  # pylint: disable=broad-except
        return None
    if raw is None or hashlib.sha256(raw).hexdigest() != expected:
        return None
    try:
        # The parser load() uses, so a duplicate key or NaN reads as unknown here
        # exactly as it would have refused the launch.
        n_trials = _config.parse_bytes(raw, uri)["budget"].get("n_trials")
    except (_config.ConfigError, KeyError, TypeError, AttributeError):
        return None
    if n_trials is None:
        # Absent or null means the default the launched job itself resolved.
        n_trials = _config.DEFAULT_N_TRIALS
    # type(), not isinstance(): a bool is not a count.
    return n_trials if type(n_trials) is int else None  # pylint: disable=unidiomatic-typecheck


@experimental(since=SINCE)
class HyperparameterOptimizationRun:
    """One hyperparameter sweep's Processing job.

    Returned by :meth:`HyperparameterOptimizer.optimize` and
    :meth:`HyperparameterOptimizer.latest_run`. Reading it never waits or polls;
    call :meth:`report` to see where the sweep stands.

    Args:
        job_name (str): The sweep's Processing job name.
        region (str): The AWS Region the job runs in.
        config_sha256 (Optional[str]): SHA-256 of the local sweep config, so
            :meth:`report` can say when it changed since the launch. None skips
            that check.
        job_arn (Optional[str]): The Processing job's ARN, when known.
    """

    def __init__(
        self,
        job_name: str,
        region: str,
        config_sha256: Optional[str] = None,
        job_arn: Optional[str] = None,
    ):
        self.job_name = job_name
        self.region = region
        self.config_sha256 = config_sha256
        self.job_arn = job_arn
        self._sagemaker_session = None

    @property
    def sagemaker_session(self):
        """The session every call uses: the default credential chain, in ``region``."""
        if self._sagemaker_session is None:
            import boto3

            from sagemaker.core.helper.session_helper import Session

            self._sagemaker_session = Session(boto_session=boto3.Session(region_name=self.region))
        return self._sagemaker_session

    def _job(self):
        return find_sweep_job(
            self.sagemaker_session.boto_session, self.region, "", job_name=self.job_name
        )

    @_telemetry_emitter(Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizationRun.status")
    def status(self) -> str:
        """Return the Processing job's status, e.g. ``"InProgress"`` or ``"Completed"``."""
        return self._job().processing_job_status

    @_telemetry_emitter(Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizationRun.stop")
    def stop(self) -> None:
        """Stop the sweep's Processing job.

        The job forwards the stop to the sweep, which stops its in-flight fine-tunes
        and evaluations and syncs the manifests once more, so a later
        :meth:`HyperparameterOptimizer.optimize` resumes from them.
        """
        self._job().stop()

    def _read_sweep(self, job) -> Dict[str, Any]:
        """The sweep's id, frozen config and manifest, as far as they have synced."""
        session = self.sagemaker_session
        job_environment = job.environment if isinstance(job.environment, dict) else {}
        manifest_prefix = job_environment.get("HPO_MANIFEST_S3_PREFIX", "")
        # Checked before any read: an empty prefix would make the key a bare
        # "sweep_id", which is not an S3 URI.
        if not manifest_prefix:
            return {"sweep_id": None}
        # The pointer is read, never created, so a status check cannot mint a new
        # sweep id (resolve_sweep_id would).
        sweep_id = (read_object(manifest_prefix + "sweep_id", session) or "").strip()
        if not sweep_id:
            return {"sweep_id": None}
        config_text = read_object(f"{manifest_prefix}sweep_{sweep_id}_config.json", session)
        manifest_uri = f"{manifest_prefix}sweep_{sweep_id}.jsonl"
        manifest = Manifest.from_text(read_object(manifest_uri, session) or "", source=manifest_uri)
        return {
            "sweep_id": sweep_id,
            "config_text": config_text,
            "config": json.loads(config_text) if config_text else {},
            "manifest": manifest,
            "job_environment": job_environment,
        }

    @_telemetry_emitter(
        Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizationRun.results"
    )
    def results(self) -> List[Dict[str, Any]]:
        """Return the scored trials, best first.

        Each item is the trial's latest manifest record (``trial_index``,
        ``candidate``, ``objective``, ``output_model_package_arn`` and more). Empty
        until a trial has scored and the sweep's config has synced, since the
        direction to rank in comes from that config.
        """
        sweep = self._read_sweep(self._job())
        if not sweep["sweep_id"] or not sweep["config_text"]:
            return []
        return sweep["manifest"].leaderboard(maximize=sweep["config"]["maximize"])

    @_telemetry_emitter(Feature.HYPERPARAMETER_OPTIMIZATION, "HyperparameterOptimizationRun.report")
    def report(self) -> str:
        """Return a plain-text report of where the sweep stands.

        Covers the job's status, how many trials have scored, failed, been pruned or
        are running, each failed trial's reason, and the scored trials ranked best
        first with their hyperparameters and model packages.
        """
        lines: List[str] = []
        say = lines.append
        job = self._job()
        status = job.processing_job_status
        job_environment = job.environment if isinstance(job.environment, dict) else {}
        say(f"Job {job.processing_job_name}: {status}, created {job.creation_time}")
        if status == "Failed":
            say(f"  Failure reason: {job.failure_reason}")
        # Everything below comes from the job and its manifests, not the local config,
        # so a local edit since launch is called out rather than mistaken for what the
        # job runs.
        launched_sha = job_environment.get("HPO_CONFIG_SHA256")
        if not launched_sha:
            say("  The job does not record which config it was launched with.")
        elif self.config_sha256 is not None and launched_sha != self.config_sha256:
            say(
                f"  The config has changed since this job was launched (now sha "
                f"{self.config_sha256}, launched with {launched_sha}). The figures below are "
                f"the launched sweep's; the new config takes effect only on a relaunch."
            )

        sweep = self._read_sweep(job)
        if not sweep["sweep_id"]:
            say("  No trials recorded yet; the job is still starting up.")
            return "\n".join(lines)
        config, manifest = sweep["config"], sweep["manifest"]
        latest = manifest.latest_by_trial()
        counts: Dict[Any, int] = {}
        for record in latest:
            counts[record.get("status")] = counts.get(record.get("status"), 0) + 1
        target = launched_target(job_environment, self.sagemaker_session)
        say(
            f"Sweep {sweep['sweep_id']}: {counts.get('Completed', 0) + counts.get('Pruned', 0)} "
            f"of {'?' if target is None else target} trials finished "
            f"({counts.get('Completed', 0)} scored, {counts.get('Pruned', 0)} stopped early; "
            f"first launch: {config.get('n_trials', '?')}), "
            f"{counts.get(STARTED_STATUS, 0)} running, {counts.get('Failed', 0)} failed "
            f"(retried or awaiting a relaunch)."
        )
        if target is None:
            say("  Trial target unknown: the job's staged config could not be read.")
        stamps = [r["created_at"] for r in manifest.records if r.get("created_at")]
        if stamps:
            # The job syncs every minute, so this trails the job by up to a minute.
            say(f"  Newest record: {max(stamps)}")
        # Per-trial reasons; the job's FailureReason is generic for a non-zero exit.
        for record in latest:
            if record.get("status") == "Failed":
                say(f"  Trial {record.get('trial_index')} failed: {record.get('failure_reason')}")

        ranked = []
        if not sweep["config_text"]:
            # Guessing the direction would rank the WORST trial first for a loss.
            say("  The sweep's config has not synced yet, so no trials are ranked.")
        else:
            ranked = manifest.leaderboard(maximize=config["maximize"])
            if not ranked:
                say("  No trial has scored yet.")
        if ranked:
            metric = config.get("objective_metric") or "objective"
            say(f"  Scored trials, best first, by {metric}:")
            for rank, record in enumerate(ranked, start=1):
                model = record.get("output_model_package_arn") or (
                    f"no model package registered; fine-tune job {record.get('ft_job_name')}"
                )
                say(f"  {rank}. trial {record['trial_index']}: {metric} = {record['objective']}")
                say(f"     Hyperparameters: {record['candidate']}")
                say(f"     Model: {model}")

        if status in ("InProgress", "Stopping"):
            say("Still running. Check again later.")
        elif status in ("Failed", "Stopped"):
            say("Not running. Call optimize() again to resume from these manifests.")
        else:
            say("Finished.")
        return "\n".join(lines)
