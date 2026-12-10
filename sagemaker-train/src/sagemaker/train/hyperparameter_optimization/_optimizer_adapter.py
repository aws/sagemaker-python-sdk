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
"""Adapter between the sweep and syne-tune's TPE searcher; the only syne-tune importer.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Optimizer Adapter

# The only module in the sweep that imports syne-tune; everything else deals in
# plain dicts of hyperparameter values.
#
# Requires `syne-tune==0.16.0` exactly: the ask/tell entry point moved in 0.16,
# so a 0.13 install fails on import here.

# Imports

import logging
import threading
from datetime import datetime, timezone

from syne_tune.backend.trial_status import Trial
from syne_tune.config_space import choice, loguniform, randint, uniform
from syne_tune.optimizer.baselines import TPE
from syne_tune.optimizer.schedulers.ask_tell_scheduler import AskTellScheduler

LOG = logging.getLogger(__name__)

# The single scalar the searcher optimizes (score or loss, the searcher does not care).
METRIC_NAME = "objective"

# Search Space Translation


def to_config_space(search_space):
    """Translate the declarative tuple search space into syne-tune domain objects."""
    config_space = {}
    for name, spec in search_space.items():
        kind = spec[0]
        if kind == "log":
            config_space[name] = loguniform(float(spec[1]), float(spec[2]))
        elif kind == "linear":
            config_space[name] = uniform(float(spec[1]), float(spec[2]))
        elif kind == "int":
            config_space[name] = randint(int(spec[1]), int(spec[2]))
        elif kind == "choice":
            # Enum-valued knobs must be categorical: an integer range would
            # propose lora_rank 47, which the recipe rejects.
            config_space[name] = choice(list(spec[1]))
        else:
            raise ValueError(
                f"{name}: unknown search-space kind {kind!r}; "
                f"expected one of 'log', 'linear', 'int', 'choice'"
            )
    return config_space


# The Adapter


class OptimizerAdapter:
    """ask/tell wrapper around a single-fidelity TPE searcher.

    :meth:`replay` once at start-up, then :meth:`propose` / :meth:`observe` per
    trial index, with :meth:`discard` for a trial that ends without a score.
    """

    def __init__(self, search_space, maximize=True):
        self.search_space = dict(search_space)
        self.maximize = maximize

        # TPE: the only model-based single-fidelity baseline in syne-tune 0.16
        # with no extra dependencies (BOTorch needs torch, BORE needs xgboost).
        self._scheduler = AskTellScheduler(
            base_scheduler=TPE(
                config_space=to_config_space(self.search_space),
                metric=METRIC_NAME,
                do_minimize=not maximize,
            )
        )
        # Proposals are held per trial index until scored. The lock serializes
        # scheduler calls: trials finish on their own threads and TPE is not
        # thread-safe.
        self._pending = {}
        self._lock = threading.Lock()

    def replay(self, records):
        """Seed the searcher with the manifest's already-scored trials.

        Ask/tell state is in memory only, so a resumed sweep relearns from the
        manifest. Failed trials are never passed here.
        """
        with self._lock:
            for record in records:
                self._tell(self._synthetic_trial(record["candidate"]), record["objective"])
        if records:
            LOG.info("replayed %d scored trial(s) into the searcher", len(records))

    def propose(self, trial_index):
        """The next candidate for ``trial_index``, as a plain dict of knob -> value."""
        with self._lock:
            trial = self._scheduler.ask()
            self._pending[trial_index] = trial
        return dict(trial.config)

    def observe(self, trial_index, candidate, objective):
        """Report a scored trial back to the searcher."""
        with self._lock:
            trial = self._pending.pop(trial_index, None)
            if trial is None or not self._is_same_candidate(trial.config, candidate):
                # Re-attempt after relaunch: an earlier process proposed this candidate.
                trial = self._synthetic_trial(candidate)
            self._tell(trial, objective)

    def discard(self, trial_index):
        """Forget the proposal for a trial that ended without a score."""
        with self._lock:
            self._pending.pop(trial_index, None)

    # -- internals ---------------------------------------------------------

    def _tell(self, trial, objective):
        self._scheduler.tell(trial, {METRIC_NAME: float(objective)})

    def _synthetic_trial(self, candidate):
        """A ``Trial`` for a candidate this searcher never proposed.

        ``tell()`` reads only ``trial_id`` and ``config``. ``trial_counter`` is
        advanced by hand so a later ``ask()`` cannot reuse the id.
        """
        trial = Trial(
            trial_id=self._scheduler.trial_counter,
            config=self._coerce(candidate),
            creation_time=datetime.now(timezone.utc),
        )
        self._scheduler.trial_counter += 1
        return trial

    def _coerce(self, candidate):
        """Restore config-space types to manifest values (JSON or DescribeTrainingJob strings)."""
        coerced = {}
        for name, value in candidate.items():
            spec = self.search_space.get(name)
            if spec is None:
                coerced[name] = value
                continue
            kind = spec[0]
            if kind in ("log", "linear"):
                coerced[name] = float(value)
            elif kind == "int":
                coerced[name] = int(float(value))
            elif kind == "choice":
                coerced[name] = _match_choice(value, spec[1])
            else:
                coerced[name] = value
        return coerced

    def _is_same_candidate(self, config, candidate):
        coerced = self._coerce(candidate)
        return all(config.get(name) == value for name, value in coerced.items())


def _match_choice(value, allowed):
    """Return the declared member of ``allowed`` that ``value`` stands for.

    Compared as strings so ``"32"`` matches ``32``. An unmatched value means the
    manifest was written against a different search space, so it is refused
    here with a clear error instead of tripping syne-tune's opaque assertion.
    """
    for member in allowed:
        if member == value or str(member) == str(value):
            return member
    raise ValueError(
        f"{value!r} is not one of the declared choices {allowed!r}. The manifest "
        f"was written against a different search space, so its trials are not "
        f"comparable to this sweep's: start a fresh sweep, or migrate the manifest."
    )
