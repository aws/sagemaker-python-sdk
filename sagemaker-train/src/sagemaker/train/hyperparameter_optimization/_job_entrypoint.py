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
"""Main process of the sweep's Processing job, after :mod:`._bootstrap` installed the SDK.

Pulls the manifests from S3, runs the sweep (:mod:`._sweep`) as a child process,
and syncs the manifests back every minute and once at exit. A stop signal (job
stopped or time limit) is forwarded to the sweep, which stops its in-flight
fine-tunes and evaluations.

Started by the bootstrap with ``os.execv``, so it keeps PID 1. Environment
variables read here, set by the launcher: ``HPO_MANIFEST_S3_PREFIX``,
``HPO_CONFIG_PATH`` and ``HPO_CONFIG_SHA256``.
"""

import json
import os
import signal
import subprocess
import sys
import threading

from sagemaker.train.hyperparameter_optimization import _config

#: Env the launcher always sets; a missing one means this is not its job.
REQUIRED_ENV = ("HPO_MANIFEST_S3_PREFIX", "HPO_CONFIG_PATH", "HPO_CONFIG_SHA256")
JOB_CONFIG = "/opt/ml/config/processingjobconfig.json"
#: The job's working copy of the project directory. Not under input/, which holds
#: the code SageMaker downloaded.
WORK_DIR = "/opt/ml/processing/work"
MANIFEST_DIR = os.path.join(WORK_DIR, "manifests", "tuning", "hpo")
SYNC_INTERVAL_SECONDS = 60
SWEEP_MODULE = "sagemaker.train.hyperparameter_optimization._sweep"


class NotInLaunchedJob(RuntimeError):
    """This is not the Processing job ``optimize()`` started with this config."""


def check_launched_job():
    """Refuse unless this is the launcher's job; returns the loaded config.

    The bootstrap already ran this check before installing; it is repeated so this
    process, too, reads only the bytes the launcher hashed.
    """
    refusal = (
        "the sweep job entrypoint runs only inside the Processing job "
        f"HyperparameterOptimizer.optimize() starts. {_config.NOTHING_SUBMITTED}"
    )
    missing = [key for key in REQUIRED_ENV if not os.environ.get(key)]
    if missing:
        raise NotInLaunchedJob(f"{', '.join(missing)} not set. {refusal}")
    if not os.path.isfile(JOB_CONFIG):
        raise NotInLaunchedJob(f"{JOB_CONFIG} is missing. {refusal}")
    config_path = os.environ["HPO_CONFIG_PATH"]
    if not os.path.isfile(config_path):
        raise NotInLaunchedJob(f"{config_path} is missing. {refusal}")
    loaded = _config.load(config_path)
    expected = os.environ["HPO_CONFIG_SHA256"]
    if loaded.sha256 != expected:
        raise NotInLaunchedJob(
            f"the staged sweep_config.json has sha {loaded.sha256}, but HPO_CONFIG_SHA256 "
            f"is {expected}. {refusal}"
        )
    return loaded


def job_arn():
    """This Processing job's ARN, from the config file SageMaker writes."""
    with open(JOB_CONFIG, encoding="utf-8") as handle:
        return json.load(handle)["ProcessingJobArn"]


def exit_status(returncode):
    """A child killed by signal N reports -N; exit 128+N, as a shell would."""
    return 128 - returncode if returncode < 0 else returncode


def main():
    """Sync the manifests, run the sweep, forward a stop, and sync again at exit."""
    state = {"sweep": None, "stop_signal": None, "forwarded": False}

    def forward(signal_number, _frame):
        print(f"received signal {signal_number}", flush=True)
        state["stop_signal"] = signal_number
        # The sweep's handler stops its jobs; this process forwards and keeps syncing.
        if state["sweep"] is not None:
            state["forwarded"] = True
            state["sweep"].send_signal(signal_number)

    for signal_number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signal_number, forward)
    # The bootstrap blocked these before execv; a stop held pending since then is
    # delivered to forward() now, and the check before the sweep starts sees it.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT, signal.SIGTERM})

    loaded = check_launched_job()
    _config.raise_for_errors(_config.validate(loaded.data))
    arn = job_arn()
    region = arn.split(":")[3]
    # The bootstrap set these before the SDK existed; set again, same values.
    _config.apply_env(loaded.data, region=region)

    import boto3

    from sagemaker.core.helper.session_helper import Session
    from sagemaker.core.s3 import S3Downloader, S3Uploader

    manifest_prefix = os.environ["HPO_MANIFEST_S3_PREFIX"]
    # Downloads need the trailing "/" so the prefix cannot match hpo-jobs/; uploads
    # must not have it, or every key gets an empty "//" path segment.
    upload_prefix = manifest_prefix.rstrip("/")
    session = Session(boto_session=boto3.Session(region_name=region))

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    # Empty on first launch; on a relaunch, earlier manifests so the sweep resumes.
    S3Downloader.download(manifest_prefix, MANIFEST_DIR, sagemaker_session=session)

    if state["stop_signal"] is not None:
        print("stopped before the sweep started; nothing was submitted", flush=True)
        sys.exit(exit_status(-state["stop_signal"]))  # pylint: disable=invalid-unary-operand-type

    sync_lock = threading.Lock()

    def sync():
        # One upload at a time: the timer and the final sync must not overlap.
        with sync_lock:
            S3Uploader.upload(MANIFEST_DIR, upload_prefix, sagemaker_session=session)

    # Named variables only, inherited by the sweep; documented in its module.
    os.environ["HPO_PROJECT_DIR"] = WORK_DIR
    os.environ["HPO_LINEAGE_SOURCE_ARN"] = arn
    state["sweep"] = subprocess.Popen(  # pylint: disable=consider-using-with
        [sys.executable, "-m", SWEEP_MODULE]
    )
    # A signal that landed between the check above and Popen had no sweep to reach.
    if state["stop_signal"] is not None and not state["forwarded"]:
        state["sweep"].send_signal(state["stop_signal"])

    stop_syncing = threading.Event()

    def sync_periodically():
        while not stop_syncing.wait(SYNC_INTERVAL_SECONDS):
            try:
                sync()
            # The next sync, or the final one, retries.
            except Exception as exc:  # pylint: disable=broad-except
                print(f"manifest sync failed, will retry: {exc}", flush=True)

    syncer = threading.Thread(target=sync_periodically, name="manifest-sync", daemon=True)
    syncer.start()

    returncode = state["sweep"].wait()
    stop_syncing.set()
    syncer.join()
    # Final sync. If it fails, the job fails rather than succeed with trials missing from S3.
    sync()
    print(f"sweep exited with code {returncode}; manifests synced to {manifest_prefix}", flush=True)
    # Non-zero marks the Processing job Failed, with the reason in its logs.
    sys.exit(exit_status(returncode))


if __name__ == "__main__":
    main()
