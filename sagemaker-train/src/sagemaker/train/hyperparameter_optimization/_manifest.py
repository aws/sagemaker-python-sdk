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
"""The sweep's trial manifest: every trial already paid for, as JSON lines.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Trial Manifest

# The sweep's memory. Every trial is appended as one JSON line when it starts
# and again when it finishes, so a sweep that dies never loses a paid-for trial
# and can find one that was still running. Re-running the script resumes from it.
# Stdlib only: pure bookkeeping.

# Imports

import copy
import io
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone

# Stdlib-only sibling; the frozen reward prompt must match the canonical name
# the config check uses, and the frozen package group the one the sweep registers into.
from sagemaker.train.hyperparameter_optimization._config import canon, model_package_group

LOG = logging.getLogger(__name__)

#: A trial that early stopping cut short. Unlike "Failed": not re-attempted on
#: resume, does not halt the sweep, has no objective. It still cost tokens, so it
#: stays in the manifest and the cost report.
PRUNED_STATUS = "Pruned"

#: Written when a trial begins, before anything is submitted. Reserves the trial
#: index (and so its job names) and lets a relaunch find a job still running when
#: the sweep died. No cost or objective; the end record follows under the same index.
STARTED_STATUS = "Started"


class SweepConfigChanged(RuntimeError):
    """The script's settings no longer match the sweep it would resume."""


# Sweep Identity


def resolve_sweep_id(hpo_dir, slug=None):
    """This sweep's id: read it back if it exists, otherwise mint one and store it.

    The id goes in every job name and job discovery searches on it, so it must be
    UNIQUE per sweep (else one sweep adopts another's fine-tune) and STABLE across
    a resume (else the resumed sweep cannot see its jobs and pays for them again).
    A random suffix gives uniqueness; a pointer file at a FIXED path gives
    stability. ``slug`` is only for human legibility.

    Lookup runs pointer -> id -> manifest path, never the reverse, so the id stays
    out of the config block: a wrong id silently starts a fresh, fully re-billed sweep.

    Written BEFORE the first job is submitted, so a sweep that dies between
    creating and recording its first job can still find it.
    """
    path = sweep_id_pointer(hpo_dir)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            existing = handle.read().strip()
        if existing:
            LOG.info("resuming sweep %s", existing)
            return existing

    sweep_id = _mint_sweep_id(slug)
    os.makedirs(os.path.abspath(hpo_dir), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(sweep_id + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    LOG.info("starting sweep %s", sweep_id)
    return sweep_id


def sweep_id_pointer(hpo_dir):
    """The one path that does NOT vary by sweep id — where resume starts."""
    return os.path.join(os.path.abspath(hpo_dir), "sweep_id")


def manifest_path_for(hpo_dir, sweep_id):
    """This sweep's own manifest, so several sweeps can share one directory."""
    return os.path.join(os.path.abspath(hpo_dir), f"sweep_{sweep_id}.jsonl")


def config_path_for(hpo_dir, sweep_id):
    """Where the frozen search space and launch settings are recorded."""
    return os.path.join(os.path.abspath(hpo_dir), f"sweep_{sweep_id}_config.json")


def trials_dir_for(hpo_dir):
    """Per-trial files, DERIVED from the manifest — see :meth:`Manifest.append`."""
    return os.path.join(os.path.abspath(hpo_dir), "trials")


#: Characters reserved for the trial suffix in a job name. `:02d` is a MINIMUM
#: width, so trial 100 yields `-t100`; reserve for 4 digits to stay under the
#: 63-character job-name limit.
TRIAL_SUFFIX_ROOM = len("-t9999")


def _mint_sweep_id(slug=None):
    """``<slug>-<8 random hex>``, trimmed to what a job name can carry."""
    suffix = uuid.uuid4().hex[:8]
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", str(slug or "sweep")).strip("-").lower()
    cleaned = re.sub(r"-{2,}", "-", cleaned) or "sweep"
    # A job name allows 48 characters before the SDK's timestamp; the "hpo-"
    # prefix and the trial suffix take the rest.
    room = 48 - len("hpo-") - TRIAL_SUFFIX_ROOM - len(suffix) - 1
    return f"{cleaned[:room].strip('-')}-{suffix}" if room > 0 else suffix


# Record Construction


def utcnow_iso():
    """Timestamp for a record, ISO-8601 with an explicit UTC offset."""
    return datetime.now(timezone.utc).isoformat()


def make_record(
    trial_index,
    candidate,
    ft_job_name,
    eval_job_name=None,
    status=None,
    ft_status=None,
    eval_status=None,
    objective=None,
    ft_billable_tokens=None,
    eval_billable_tokens=None,
    ft_seconds=None,
    eval_seconds=None,
    output_model_package_arn=None,
    failure_reason=None,
    created_at=None,
    asha_rungs=None,
):
    """One trial's full record.

    ``status`` is the required trial-level rollup: "Completed" means fine-tune AND
    evaluation succeeded AND an objective was read; otherwise "Failed", "Pruned"
    (early stopping cut it short), or "Started" (no end record yet).

    ``ft_status`` and ``eval_status`` are the jobs' OWN statuses, so a trial whose
    evaluation died can be told apart from one whose fine-tune never ran.

    A trial can appear more than once with the same ``trial_index``: a failed
    attempt is kept and its re-attempt appends another record, because the failed
    attempt still cost tokens and the cost report is built from every record.
    """
    if status is None:
        # No default on purpose: completed(), unfinished() and the cost report key on it.
        raise ValueError("make_record needs an explicit status")
    return {
        "trial_index": trial_index,
        "candidate": dict(candidate),
        "ft_job_name": ft_job_name,
        "eval_job_name": eval_job_name,
        "status": status,
        "ft_status": ft_status,
        "eval_status": eval_status,
        "objective": objective,
        "ft_billable_tokens": ft_billable_tokens,
        "eval_billable_tokens": eval_billable_tokens,
        "ft_seconds": ft_seconds,
        "eval_seconds": eval_seconds,
        "output_model_package_arn": output_model_package_arn,
        "failure_reason": failure_reason,
        "created_at": created_at or utcnow_iso(),
        # Rung readings, so a resumed sweep can rebuild its ASHA rung history.
        "asha_rungs": dict(asha_rungs) if asha_rungs else None,
    }


# Manifest


class Manifest:
    """Append-only JSONL trial log, loaded on construction.

    ``trials_dir``, when given, also gets one JSON file per trial. Those files are
    DERIVED and never read back: only the JSONL is consulted by resume, the
    searcher and the cost report. It alone carries ORDER, and a single fsync'd
    append is the atomic commit that makes a paid-for trial survive a kill.
    """

    def __init__(self, path, trials_dir=None):
        self.path = path
        self.trials_dir = trials_dir
        self._records = []
        # Trials run on worker threads. One lock covers every read, write and index
        # reservation, so the manifest is safe from any thread: appends cannot
        # interleave (or be cut by another thread's torn-line repair) and indexes
        # stay unique. Re-entrant: start_trial appends while holding it.
        self._lock = threading.RLock()
        if path is not None and os.path.exists(path):
            self._records = self._read(path)
            LOG.info("loaded %d prior trial(s) from %s", len(self._records), path)

    @classmethod
    def from_text(cls, text, source):
        """A read-only view of an in-memory manifest (e.g. from S3), parsed as on disk.

        ``source`` only names the manifest in errors. The view has no path, so
        ``append`` raises.
        """
        manifest = cls(path=None)
        manifest._records = cls._parse(io.StringIO(text), source)
        return manifest

    @staticmethod
    def _read(path):
        with open(path, "r", encoding="utf-8") as handle:
            return Manifest._parse(handle, path)

    @staticmethod
    def _parse(raw_lines, source):
        """Every trial in the manifest, tolerating exactly one kind of damage.

        A torn FINAL line (process killed mid-write) is skipped. Damage anywhere
        else raises: skipping a mid-file line would silently drop a paid-for trial
        from the searcher, the resume check and the cost report.
        """
        lines = [line.strip() for line in raw_lines if line.strip()]

        records = []
        for line_number, line in enumerate(lines, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if line_number != len(lines):
                    raise ValueError(
                        f"{source} line {line_number} of {len(lines)} is not valid JSON "
                        f"({exc}). Only a torn LAST line is an expected write; damage "
                        f"in the middle of the file means a completed trial would be "
                        f"silently dropped, so the sweep is refusing to guess. Inspect "
                        f"the file before re-running."
                    ) from exc
                LOG.warning("skipping torn final line in %s: %s", source, exc)
        return records

    @property
    def records(self):
        """Return a copy of every record, oldest first."""
        with self._lock:
            return list(self._records)

    def __len__(self):
        """Return how many records the manifest holds."""
        with self._lock:
            return len(self._records)

    def _truncate_torn_final_line(self):
        """Drop a partial final line before appending after it.

        `_read` skips a torn final line in memory, but the bytes stay on disk with
        no trailing newline, so an "a"-mode append would merge into them. The merged
        line is then either skipped as torn (losing a billed trial) or, once another
        record follows, rejected as mid-file damage (blocking resume). The torn
        record never finished writing, so truncating loses nothing.
        """
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            return
        with open(self.path, "rb+") as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
            handle.seek(0)
            cut = handle.read().rfind(b"\n") + 1  # 0 when there is no newline at all
            LOG.warning(
                "%s ends mid-record, which is what a process killed mid-write leaves. "
                "Dropping those %d incomplete byte(s) before appending.",
                self.path,
                os.path.getsize(self.path) - cut,
            )
            handle.seek(cut)
            handle.truncate()

    def append(self, record):
        """Append one record to the manifest file and to memory."""
        if self.path is None:
            raise RuntimeError(
                "this manifest is a read-only view (from_text); it cannot be appended to"
            )
        with self._lock:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            self._truncate_torn_final_line()
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                # fsync so a kill right after this cannot lose an already-billed trial.
                os.fsync(handle.fileno())
            self._records.append(record)
            # Only after the commit above, and never in a way that can undo it.
            self._write_derived_trial_file(record)

    def _write_derived_trial_file(self, record):
        """One JSON file per trial, for reading a single trial without the whole log.

        Best-effort: the trial is already committed, so a failure here only warns
        rather than aborting the sweep over a convenience file.
        """
        if not self.trials_dir:
            return
        try:
            os.makedirs(self.trials_dir, exist_ok=True)
            index = record.get("trial_index")
            name = f"t{index:02d}.json" if isinstance(index, int) else "t-unknown.json"
            path = os.path.join(self.trials_dir, name)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2)
                handle.write("\n")
        except Exception as exc:  # noqa: BLE001 — see the docstring
            LOG.warning(
                "could not write the per-trial file for trial %s (%s). The trial IS "
                "recorded in %s, which is what resume and the cost report read.",
                record.get("trial_index"),
                exc,
                self.path,
            )

    def completed(self):
        """Trials that produced an objective — what the optimizer is shown."""
        return [
            r
            for r in self.records
            if r.get("status") == "Completed" and r.get("objective") is not None
        ]

    def leaderboard(self, maximize=True):
        """Return the completed trials, best objective first."""
        return sorted(self.completed(), key=lambda r: float(r["objective"]), reverse=maximize)

    def best(self, maximize=True):
        """The sweep winner: an argmax over recorded objectives.

        Not asked of the searcher: syne-tune's ``AskTellScheduler.best_trial()``
        raises against the new-style single-objective baselines (including TPE).
        """
        ranked = self.leaderboard(maximize=maximize)
        return ranked[0] if ranked else None

    def next_trial_index(self):
        """Return the index after the highest one recorded, 1 for an empty manifest."""
        with self._lock:
            if not self._records:
                return 1
            return max(r.get("trial_index", 0) for r in self._records) + 1

    def start_trial(self, candidate, trial_index=None):
        """Reserve a trial index and record that the trial has begun. Returns the index.

        Call before submitting anything. With ``trial_index`` None a new index is
        reserved; pass an unfinished trial's index to re-attempt it, as a relaunch does.
        """
        with self._lock:
            index = trial_index if trial_index is not None else self.next_trial_index()
            self.append(
                make_record(
                    trial_index=index,
                    candidate=candidate,
                    ft_job_name=None,
                    status=STARTED_STATUS,
                )
            )
            return index

    def record_evaluation_submitted(
        self, trial_index, candidate, ft_job_name, eval_job_name, output_model_package_arn
    ):
        """Record a trial's evaluation as soon as its job exists, before the trial ends.

        A Started record, so the attempt stays open. It carries the job name because
        an evaluation can be found again only by name (the SDK cannot list them), so
        without it a sweep that dies mid-evaluation would pay for the evaluation twice.
        """
        self.append(
            make_record(
                trial_index=trial_index,
                candidate=candidate,
                ft_job_name=ft_job_name,
                eval_job_name=eval_job_name,
                output_model_package_arn=output_model_package_arn,
                status=STARTED_STATUS,
            )
        )

    def submitted_evaluation(self, trial_index):
        """``(eval_job_name, output_model_package_arn)`` of the trial's newest evaluation, or None.

        What a relaunch hands the runner so it adopts that evaluation instead of
        submitting another; the runner still checks the job evaluated this package.
        None when no record of the trial names an evaluation: it evaluates afresh.
        """
        with self._lock:
            for record in reversed(self._records):
                if record.get("trial_index") == trial_index and record.get("eval_job_name"):
                    return record["eval_job_name"], record.get("output_model_package_arn")
        return None

    def latest_by_trial(self):
        """The most recent record for each trial index (its current state), in index order."""
        with self._lock:
            latest = {}
            for record in self._records:
                latest[record.get("trial_index")] = record
        return [latest[i] for i in sorted(latest, key=lambda i: (i is None, i))]

    def finished(self):
        """Trials that count toward n_trials: scored, or stopped early by ASHA.

        A pruned trial is finished (it is never re-run), so it uses up one of the
        n_trials the user asked for, the same as a scored one.
        """
        return [
            r
            for r in self.latest_by_trial()
            if (r.get("status") == "Completed" and r.get("objective") is not None)
            or r.get("status") == PRUNED_STATUS
        ]

    def unfinished(self):
        """Every trial a relaunch must pick up again, oldest first.

        Latest record Started (a job may still be running: adopt, do not resubmit)
        or Failed (infrastructure fault: re-attempt). Pruned is finished; re-running
        it would pay twice.
        """
        return [r for r in self.latest_by_trial() if r.get("status") in (STARTED_STATUS, "Failed")]

    def total_billable_tokens(self):
        """Tokens across every record, failed attempts included."""
        return sum(
            (r.get("ft_billable_tokens") or 0) + (r.get("eval_billable_tokens") or 0)
            for r in self.records
        )


# Sweep-Level Artifacts


#: Config keys whose value changes what a recorded objective MEANS, so a resume
#: must refuse if any changed. Every evaluation field is one. Others (n_trials,
#: label, limits) may change freely.
#: The reward fields define an RL trial's training signal, and the package group
#: holds every trial's model, so a change to either splits the sweep's results.
#: The recipe family picks the metric ft_loss and early stopping read, so a recipe
#: moved to another trainer would score trials on a different metric.
RESUME_CRITICAL_KEYS = (
    "technique",
    "base_model",
    "recipe_family",
    "training_dataset",
    "search_space",
    "objective_source",
    "eval_criteria",
    "eval_dataset",
    "eval_sample_record_count",
    "eval_judge_model",
    "eval_s3_output_path",
    "eval_role_arn",
    "eval_options",
    "eval_objective_metric",
    "maximize",
    "custom_reward_function",
    "reward_model_id",
    "reward_prompt",
    "model_package_group_name",
)


def frozen_config(data, resolved):
    """The sweep's frozen config: every resume-critical key plus report-only keys.

    ``data`` is a sweep_config.json that passed ``sweep_config.validate``.
    ``resolved`` is ``sweep_config.resolved(data)`` plus ``search_space``,
    ``sweep_id``, ``maximize``, ``recipe_family`` and ``objective_metric``, known
    only once the sweep id is minted and the scorer is built. The package group is derived from
    ``data`` and ``sweep_id`` by ``sweep_config.model_package_group``. Never changes
    either argument.
    """
    for key in ("sweep_id", "maximize", "search_space", "recipe_family"):
        if resolved.get(key) is None:
            raise ValueError(f"frozen_config needs resolved[{key!r}]; it is not set.")
    finetune = data["finetune"]
    technique = finetune["technique"]
    eval_score = data["objective"]["source"] == "eval_score"

    prompt = finetune.get("reward_prompt")
    if technique == "rlaif_builtin" and prompt is not None:
        # Canonical, so "Builtin.COT" and "cot" are the same sweep.
        prompt = canon(prompt)

    group_name = finetune.get("model_package_group_name")
    return {
        "sweep_id": resolved["sweep_id"],
        "sweep_label": data["project"]["sweep_label"],
        "technique": technique,
        "base_model": finetune["base_model"],
        "recipe_family": resolved["recipe_family"],
        "training_dataset": finetune["training_dataset"],
        # From resolved, so an absent budget.n_trials freezes as its default.
        "n_trials": resolved["n_trials"],
        "search_space": copy.deepcopy(resolved["search_space"]),
        "objective_source": data["objective"]["source"],
        "eval_criteria": resolved["eval_criteria"] if eval_score else None,
        "eval_dataset": resolved["eval_dataset"] if eval_score else None,
        "eval_sample_record_count": resolved["eval_sample_record_count"] if eval_score else None,
        "eval_judge_model": resolved["eval_judge_model"] if eval_score else None,
        "eval_s3_output_path": resolved["eval_s3_output_path"] if eval_score else None,
        "eval_role_arn": resolved["eval_role_arn"] if eval_score else None,
        "eval_options": resolved["eval_options"] if eval_score else None,
        "eval_objective_metric": resolved["eval_objective_metric"] if eval_score else None,
        "objective_metric": resolved.get("objective_metric"),
        "maximize": resolved["maximize"],
        "custom_reward_function": finetune.get("custom_reward_function"),
        "reward_model_id": finetune.get("reward_model_id"),
        "reward_prompt": prompt,
        "model_package_group_name": group_name,
        "model_package_group": model_package_group(data, resolved["sweep_id"]),
        "region": data["aws"]["region"],
        "account_id": data["aws"]["account_id"],
    }


def _refuse_a_changed_sweep(path, config):
    """Raise when this run is not the sweep the frozen config describes.

    Editing sweep_config.json and relaunching RESUMES (fixed-path pointer), so
    without this check earlier scores would be mixed with ones measuring something else.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            frozen = json.load(handle)
    except (OSError, ValueError) as exc:
        LOG.warning("could not read %s (%s), so the resume could not be checked", path, exc)
        return

    differences = []
    for key in RESUME_CRITICAL_KEYS:
        was, now = frozen.get(key), config.get(key)
        # Compared as JSON so dict and list ordering cannot read as a change.
        if json.dumps(was, sort_keys=True, default=str) != json.dumps(
            now, sort_keys=True, default=str
        ):
            differences.append(f"  {key}: was {was!r}, now {now!r}")
    if not differences:
        return

    raise SweepConfigChanged(
        "this sweep was launched with a different configuration, so resuming it would "
        "mix results that do not measure the same thing:\n"
        + "\n".join(differences)
        + f"\n\nThe trials already in the manifest were scored under the old settings. To "
        f"run the new settings as their own sweep, pass a new project_name, or delete "
        f"{os.path.dirname(path)} to discard the old sweep and everything it paid for."
    )


def write_sweep_config(path, config):
    """Freeze what this sweep was launched with, once, before anything is submitted.

    Records the search space and settings, since sweep_config.json may be edited
    between launches. Never overwritten: a resumed sweep keeps the config its trials
    were actually run under.
    """
    if os.path.exists(path):
        _refuse_a_changed_sweep(path, config)
        LOG.info("keeping the existing sweep config at %s", path)
        return False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True
