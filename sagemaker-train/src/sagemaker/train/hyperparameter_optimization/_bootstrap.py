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
"""First process of the sweep's Processing job: check, install, then hand over.

The job's image has no SageMaker SDK, so nothing in this package can be imported
until it is installed. ``HyperparameterOptimizer.optimize()`` therefore stages this
file, beside ``_config.py`` (stdlib only), as loose files, and the container runs
it with ``python3``. It:

1. checks that the staged ``sweep_config.json`` is the one the launcher hashed,
   and validates it, before anything is installed;
2. routes SageMaker clients to the configured endpoint and the job's region;
3. checks the SHA-256 of every staged wheel
   against the hashes the launcher put in the job's environment;
4. installs ``syne-tune==0.16.0`` from its hash-checked PyPI wheel, then the SDK
   (the staged wheels, or the user's version from PyPI) and the rest of the
   dependencies, then runs ``pip check``;
5. replaces itself with ``python -m sagemaker.train.hyperparameter_optimization.
   _job_entrypoint``, which keeps PID 1 so it receives the stop signal.

Stdlib only. Environment variables read here, all set by the launcher:

* ``HPO_MANIFEST_S3_PREFIX``: where the manifests live
* ``HPO_CONFIG_PATH``: the staged sweep_config.json
* ``HPO_CONFIG_SHA256``: SHA-256 of the approved sweep_config.json bytes
* ``HPO_INSTALL_SHA256``: SHA-256 of the staged ``install_sha256.json``, a JSON
  object mapping each staged wheel (``wheels/<name>``) to its SHA-256; the
  object is empty when the job installs from PyPI
* ``HPO_INSTALL_REQUIREMENTS``: JSON list, what pip installs besides the wheels
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile

if __package__:  # imported from the installed package (tests, the launcher)
    from sagemaker.train.hyperparameter_optimization import _config
else:  # run in the job as a loose file: _config.py is staged beside it, stdlib only
    import _config  # pylint: disable=import-error

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
#: Env the launcher always sets; a missing one means this is not its job.
REQUIRED_ENV = (
    "HPO_MANIFEST_S3_PREFIX",
    "HPO_CONFIG_PATH",
    "HPO_CONFIG_SHA256",
    "HPO_INSTALL_SHA256",
    "HPO_INSTALL_REQUIREMENTS",
)
JOB_CONFIG = "/opt/ml/config/processingjobconfig.json"
#: The staged wheels' directory, relative to CODE_DIR.
WHEELS_DIR = "wheels"
#: The staged list of wheel hashes, relative to CODE_DIR.
INSTALL_MANIFEST = "install_sha256.json"
#: The image's own toolkits pin old boto3/protobuf, which the install upgrades. The
#: sweep never imports them, so their conflicts are expected; a conflict in any
#: other distribution still fails the job.
PIP_CHECK_IGNORED = ("sagemaker-training", "sagemaker-sklearn-container")
#: The searcher's exact release; the ask/tell entry point moved in 0.16.
SYNE_TUNE_REQUIREMENT = "syne-tune==0.16.0"
#: SHA-256 of syne_tune-0.16.0-py3-none-any.whl on PyPI, the release's only wheel.
#: Checked by pip before the wheel is installed.
SYNE_TUNE_WHEEL_SHA256 = "c67d8f0790640f7765d0cbee93514d1a46e833231e7f99d18e03f695b3a54d3f"
ENTRYPOINT_MODULE = "sagemaker.train.hyperparameter_optimization._job_entrypoint"


class NotInLaunchedJob(RuntimeError):
    """This is not the Processing job ``optimize()`` started with this config."""


class InstallFilesChanged(RuntimeError):
    """A staged wheel is not the one the launcher hashed."""


def _refusal():
    return (
        "the sweep job runs only inside the Processing job "
        f"HyperparameterOptimizer.optimize() starts. {_config.NOTHING_SUBMITTED}"
    )


def check_launched_job():
    """Refuse, before anything is installed, unless this is the launcher's job.

    Returns the loaded config. The hash binds the user's approval to this job: the
    staged bytes must be exactly the ones the launcher hashed. Nothing here can be
    satisfied by a value this process sets itself.
    """
    missing = [key for key in REQUIRED_ENV if not os.environ.get(key)]
    if missing:
        raise NotInLaunchedJob(f"{', '.join(missing)} not set. {_refusal()}")
    if not os.path.isfile(JOB_CONFIG):
        raise NotInLaunchedJob(f"{JOB_CONFIG} is missing. {_refusal()}")
    config_path = os.environ["HPO_CONFIG_PATH"]
    if not os.path.isfile(config_path):
        raise NotInLaunchedJob(f"{config_path} is missing. {_refusal()}")
    loaded = _config.load(config_path)
    expected = os.environ["HPO_CONFIG_SHA256"]
    if loaded.sha256 != expected:
        raise NotInLaunchedJob(
            f"the staged sweep_config.json has sha {loaded.sha256}, but HPO_CONFIG_SHA256 "
            f"is {expected}. {_refusal()}"
        )
    return loaded


def sha256_of(path):
    """The SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_install_manifest(code_dir, expected_sha256):
    """Return the staged wheel-hash map, after checking the file's own SHA-256.

    The map lives in a staged file because it can pass the 256-character cap on a
    job environment value; only its digest is in ``HPO_INSTALL_SHA256``.
    """
    path = os.path.join(code_dir, INSTALL_MANIFEST)
    if not os.path.isfile(path):
        raise InstallFilesChanged(
            f"{INSTALL_MANIFEST} was hashed at launch but is not staged. "
            f"{_config.NOTHING_SUBMITTED}"
        )
    actual = sha256_of(path)
    if actual != expected_sha256:
        raise InstallFilesChanged(
            f"{INSTALL_MANIFEST} has sha {actual}, but HPO_INSTALL_SHA256 is "
            f"{expected_sha256}. {_config.NOTHING_SUBMITTED}"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def check_install_files(code_dir, expected):
    """Refuse unless the staged wheels are exactly the hashed ones.

    ``expected`` maps a path relative to ``code_dir`` to its SHA-256. Every listed
    file must exist and match, and no other wheel may be staged, so a file added or
    swapped in S3 after the launch is never installed. Returns the wheel paths.
    """
    if not isinstance(expected, dict):
        raise InstallFilesChanged(f"{INSTALL_MANIFEST} is not a JSON object.")
    for relative, sha in sorted(expected.items()):
        path = os.path.normpath(os.path.join(code_dir, relative))
        if os.path.dirname(path) != os.path.join(code_dir, WHEELS_DIR):
            raise InstallFilesChanged(f"{relative!r} is not in the staged wheels directory.")
        if not os.path.isfile(path):
            raise InstallFilesChanged(f"{relative} was hashed at launch but is not staged.")
        actual = sha256_of(path)
        if actual != sha:
            raise InstallFilesChanged(
                f"{relative} has sha {actual}, but the launch recorded {sha}. "
                f"{_config.NOTHING_SUBMITTED}"
            )
    wheels_dir = os.path.join(code_dir, WHEELS_DIR)
    staged = sorted(os.listdir(wheels_dir)) if os.path.isdir(wheels_dir) else []
    hashed = {os.path.basename(r) for r in expected if r.startswith(WHEELS_DIR + "/")}
    extra = [name for name in staged if name not in hashed]
    if extra:
        raise InstallFilesChanged(
            f"staged wheels not hashed at launch: {', '.join(extra)}. "
            f"{_config.NOTHING_SUBMITTED}"
        )
    return [os.path.join(wheels_dir, name) for name in staged]


def normalized(name):
    """A distribution name as pip prints it, lower case with dashes."""
    return name.lower().replace("_", "-")


def check_dependencies():
    """Run pip check, failing on any conflict outside PIP_CHECK_IGNORED."""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False
    )
    if result.returncode == 0:
        return
    # Each line names the conflicting distribution first, e.g.
    # "sagemaker-training 4.8.0 has requirement boto3==1.28.57, but you have ...".
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    real = [line for line in lines if normalized(line.split()[0]) not in PIP_CHECK_IGNORED]
    for line in lines:
        print(f"pip check: {line}", flush=True)
    if real or not lines:
        if result.stderr.strip():
            print(result.stderr, flush=True)
        raise RuntimeError("pip check found conflicts outside the image's own toolkits")
    print("pip check: only the image's own toolkits conflict; ignoring", flush=True)


def install_hashed(requirement, sha256):
    """Install one PyPI wheel, without its dependencies, only if its hash matches.

    pip checks hashes per command and then needs one for every package, so the
    pinned wheel gets a command of its own. ``--only-binary`` keeps pip from
    building the source release, which has a different hash.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(f"{requirement} --hash=sha256:{sha256}\n")
        path = handle.name
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps"]
            + ["--only-binary=:all:", "--require-hashes", "-r", path],
            check=True,
        )
    finally:
        os.remove(path)


def install_dependencies(wheels, requirements):
    """Install the SDK and syne-tune.

    syne-tune is installed first, from its hash-checked wheel; the next install
    then finds it already there and adds only its dependencies. With wheels, they
    are installed with their dependencies (resolved by pip within the SDK's own
    ranges), then reinstalled with ``--no-deps`` so a PyPI release can never replace
    them. Argument lists, never a shell string.
    """
    if SYNE_TUNE_REQUIREMENT in requirements:
        install_hashed(SYNE_TUNE_REQUIREMENT, SYNE_TUNE_WHEEL_SHA256)
    pip = [sys.executable, "-m", "pip", "install", "--quiet"]
    subprocess.run(pip + list(wheels) + list(requirements), check=True)
    if wheels:
        subprocess.run(pip + ["--force-reinstall", "--no-deps"] + list(wheels), check=True)
    # After everything is installed, so every dependency is checked.
    check_dependencies()


def job_region():
    """This Processing job's region, from the config file SageMaker writes."""
    with open(JOB_CONFIG, encoding="utf-8") as handle:
        return json.load(handle)["ProcessingJobArn"].split(":")[3]


def exit_status(returncode):
    """A child killed by signal N reports -N; exit 128+N, as a shell would."""
    return 128 - returncode if returncode < 0 else returncode


def main():
    """Check the job, install the SDK, then exec the job entrypoint."""
    # First thing: as PID 1 this process ignores signals it has no handler for, so
    # a stop during install would be lost. Until the sweep exists, a stop prevents it.
    state = {"stop_signal": None}

    def remember(signal_number, _frame):
        print(f"received signal {signal_number}", flush=True)
        state["stop_signal"] = signal_number

    for signal_number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signal_number, remember)

    # Before the install, so a wrong or bad config fails before it bills minutes.
    loaded = check_launched_job()
    # Lists every problem at once.
    _config.raise_for_errors(_config.validate(loaded.data))
    # Processing containers get no default region, and some SDK modules create a
    # boto3 client at import time, which then raises NoRegionError. Set before any
    # SDK import; the entrypoint and the sweep inherit it. The job's own region, so
    # clients reach the region the job actually runs in.
    _config.apply_env(loaded.data, region=job_region())

    expected = load_install_manifest(CODE_DIR, os.environ["HPO_INSTALL_SHA256"])
    wheels = check_install_files(CODE_DIR, expected)
    install_dependencies(wheels, json.loads(os.environ["HPO_INSTALL_REQUIREMENTS"]))

    # execv resets the handlers, and PID 1 drops a signal it has no handler for.
    # Blocked, a stop stays pending through execv (the mask survives it) until
    # the entrypoint has its own handlers and unblocks.
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    if state["stop_signal"] is not None:
        print("stopped before the sweep started; nothing was submitted", flush=True)
        sys.exit(exit_status(-state["stop_signal"]))  # pylint: disable=invalid-unary-operand-type
    # Same PID, so the entrypoint is the process SageMaker signals on a stop.
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-m", ENTRYPOINT_MODULE])


if __name__ == "__main__":
    main()
