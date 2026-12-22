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
"""Dataset seam for PREPARING_DATA.

Produce train + held-out rows and convert them into APO ``evaluationSamples``.

Why a seam (not ``DataSet.split`` directly): the registry ``DataSet.split`` is
CSV-only, takes a local path, does not return the rows, and registers SFT datasets
as a side effect -- none of which fits our JSONL ``{query, response}`` eval data or
the need to build ``evaluationSamples``. So the sources here read the rows (a
pre-split pair from the caller in a run, in-memory rows offline) and
:class:`RegistryDatasetRegistrar` registers each split as a project DataSet version.

Row formats accepted (the agent's eval-dataset formats):
    OSS  : {"query": "...", "response": "...", "system": "..."?}
    Nova : {"messages": [{"role","content"}], "reference_answer": "..."?}
"""

from __future__ import absolute_import

import abc
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)

Row = Dict[str, Any]

_DEFAULT_SEED = 42
_DEFAULT_MAX_TRAIN = 100
_LABEL_FIELD = "category"  # stratify on this column when rows carry it


@dataclass
class PreparedData:
    """Output of a dataset source: train/held-out rows plus version handles."""

    train_rows: List[Row] = field(default_factory=list)
    heldout_rows: List[Row] = field(default_factory=list)
    train_version: Optional[str] = None
    heldout_version: Optional[str] = None
    train_ids: List[str] = field(default_factory=list)  # 2.2: sampled row ids recorded
    heldout_ids: List[str] = field(default_factory=list)
    seed: Optional[int] = None
    # True => the split (and its versioning) was owned upstream (e.g. the Verse
    # dataset-transformation skill); prepare_data uses the carried version handles
    # and does NOT re-register. Default False keeps the self-splitting sources
    # (Inline) registering exactly as before.
    versions_final: bool = False


def _row_id(row: Row, idx: int) -> str:
    """Stable id for a row: its own id field when present, else its source index."""
    if isinstance(row, dict):
        for key in ("id", "_id", "row_id"):
            if row.get(key) is not None:
                return str(row[key])
    return "row-%d" % idx


def _read_jsonl_ref(
    ref: Any,
    region: Optional[str] = None,
    account: Optional[str] = None,
    sagemaker_session: Any = None,
) -> List[Row]:
    """Load JSONL rows from a list (returned as-is), an ``s3://`` URI, or a local path.

    ``boto3`` is imported lazily so the module stays import-light / offline. When
    ``region`` is ``None`` the client falls back to the environment/default region
    (the in-container step sets ``AWS_DEFAULT_REGION``). ``account``, when known, is
    passed as ``ExpectedBucketOwner`` (mirrors the APO backend's S3 hygiene).
    ``sagemaker_session`` (the caller's, D10) supplies the boto session; None (a step
    container) uses the default session.
    """
    if isinstance(ref, list):
        return list(ref)
    if not isinstance(ref, str):
        raise ValueError(
            "[PySDK Error] dataset ref must be a list of rows, an s3:// URI, or a path; got %r"
            % type(ref)
        )
    if ref.startswith("s3://"):
        from .aws_clients import client as aws_client

        bucket, _, key = ref[len("s3://") :].partition("/")
        client = aws_client(sagemaker_session, "s3", region)
        kwargs: Dict[str, Any] = {"Bucket": bucket, "Key": key}
        if account:
            kwargs["ExpectedBucketOwner"] = account
        text = client.get_object(**kwargs)["Body"].read().decode("utf-8")
    else:
        with open(ref) as handle:
            text = handle.read()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _split(
    rows: List[Row],
    holdout_ratio: float = 0.2,
    seed: int = _DEFAULT_SEED,
    max_train: Optional[int] = _DEFAULT_MAX_TRAIN,
    label_field: str = _LABEL_FIELD,
) -> PreparedData:
    """Deterministic 80/20 split (2.2) with a fixed seed.

    Stratified on ``label_field`` when any row carries it, up to ``max_train`` training rows, ids
    recorded.

    Stdlib-only (``random``) so the package stays dependency-light. Held-out keeps
    the label proportions; the train cap is applied after the split so held-out is
    never starved.
    """
    rng = random.Random(seed)
    indexed = list(enumerate(rows))
    has_label = any(isinstance(r, dict) and label_field in r for _, r in indexed)
    if has_label:
        groups: Dict[Any, List] = {}
        for i, r in indexed:
            groups.setdefault(r.get(label_field, "__none__"), []).append((i, r))
    else:
        groups = {"__all__": indexed}

    train: List = []
    heldout: List = []
    for _, members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        members = list(members)
        rng.shuffle(members)
        heldout_n = int(round(len(members) * holdout_ratio))
        heldout.extend(members[:heldout_n])
        train.extend(members[heldout_n:])

    rng.shuffle(train)  # deterministic sample when capping
    if max_train is not None and len(train) > max_train:
        train = train[:max_train]

    return PreparedData(
        train_rows=[r for _, r in train],
        heldout_rows=[r for _, r in heldout],
        train_ids=[_row_id(r, i) for i, r in train],
        heldout_ids=[_row_id(r, i) for i, r in heldout],
        seed=seed,
    )


class DatasetSource(abc.ABC):
    """Produces train + held-out rows for a run."""

    @abc.abstractmethod
    def prepare(
        self,
        holdout_ratio: float = 0.2,
        seed: int = _DEFAULT_SEED,
        max_train: Optional[int] = _DEFAULT_MAX_TRAIN,
        label_field: str = _LABEL_FIELD,
    ) -> PreparedData:
        """Return train/held-out rows (and version handles when available)."""


class InlineDatasetSource(DatasetSource):
    """Rows held in memory -- offline default for tests and the A/B harness."""

    def __init__(self, rows: List[Row]):
        self.rows = list(rows)

    def to_config(self) -> Dict[str, Any]:
        """Serializable descriptor a step container rebuilds the source from."""
        return {"kind": "inline", "rows": self.rows}

    def prepare(
        self,
        holdout_ratio: float = 0.2,
        seed: int = _DEFAULT_SEED,
        max_train: Optional[int] = _DEFAULT_MAX_TRAIN,
        label_field: str = _LABEL_FIELD,
    ) -> PreparedData:
        """Split the inline rows into train and held-out sets."""
        out = _split(self.rows, holdout_ratio, seed, max_train, label_field)
        out.train_version, out.heldout_version = "inline:train", "inline:heldout"
        return out


class PreSplitDatasetSource(DatasetSource):
    """Split owned upstream (the ``dataset-transformation`` skill).

    train and held-out are supplied, not derived -- ``prepare`` returns them as-is (no ``_split``),
    so the skill's seed/ratios/stratification stay authoritative.

    ``train`` / ``heldout`` are each a list of rows (inline, for tests) OR an
    ``s3://`` URI / local path to JSONL (read lazily in ``prepare``, so the
    in-container step pulls the skill's ``split_train.jsonl`` / ``split_test.jsonl``).
    ``*_version`` carry the handles the skill already registered, so the SDK does not
    re-version. The APO per-template sample cap (``max_train``) is STILL enforced on
    the train rows here, because the skill's train split can exceed APO's limit.

    NOTE: on a pipeline run pass ``s3://`` refs, not inline rows or a
    local path -- a local path is unreadable in-container and inline rows bloat
    ``config.json``.
    """

    def __init__(
        self,
        train: Any,
        heldout: Any,
        train_version: Optional[str] = None,
        heldout_version: Optional[str] = None,
        seed: Optional[int] = None,
        region: Optional[str] = None,
        account: Optional[str] = None,
        require_heldout: bool = True,
        sagemaker_session: Any = None,
    ):
        # require_heldout=False: a run with no evaluation has no held-out rows.
        # sagemaker_session: the caller's (D10), for S3 reads in the caller's process;
        # not serialized (to_config), so a step container reads with its own role.
        self.sagemaker_session = sagemaker_session
        self.train = train
        self.heldout = heldout
        self.require_heldout = require_heldout
        self.train_version = train_version
        self.heldout_version = heldout_version
        self.seed = seed
        self.region = region
        self.account = account

    def to_config(self) -> Dict[str, Any]:
        """Serializable descriptor -- emits the refs, NOT the loaded rows."""
        return {
            "kind": "presplit",
            "train": self.train,
            "heldout": self.heldout,
            "train_version": self.train_version,
            "heldout_version": self.heldout_version,
            "require_heldout": self.require_heldout,
            "seed": self.seed,
        }

    def _handle(self, ref: Any, version: Optional[str], label: str) -> str:
        """The version handle: an explicit version, else the S3 URI, else a marker."""
        if version:
            return version
        if isinstance(ref, str) and ref.startswith("s3://"):
            return ref
        return "inline:presplit:%s" % label

    @staticmethod
    def _query_keys(rows: List[Row]) -> set:
        return {json.dumps(r.get("query", r), sort_keys=True) for r in rows if isinstance(r, dict)}

    def prepare(
        self,
        holdout_ratio: float = 0.2,
        seed: int = _DEFAULT_SEED,
        max_train: Optional[int] = _DEFAULT_MAX_TRAIN,
        label_field: str = _LABEL_FIELD,
    ) -> PreparedData:
        """Return the supplied train and held-out rows as-is (the split parameters are ignored).

        The APO sample cap still applies to the train rows.
        """
        # Split params are ignored (the split already happened upstream); the APO
        # sample cap (max_train) is still honored on the train rows.
        if holdout_ratio != 0.2 or seed != _DEFAULT_SEED:
            _logger.debug(
                "PreSplitDatasetSource ignores split params (holdout_ratio/seed); split is upstream"
            )
        session = getattr(self, "sagemaker_session", None)
        train = _read_jsonl_ref(self.train, self.region, self.account, session)
        heldout = (
            _read_jsonl_ref(self.heldout, self.region, self.account, session)
            if self.heldout or self.require_heldout
            else []
        )
        if not train:
            raise ValueError("[PySDK Error] pre-split train set is empty")
        if not heldout and self.require_heldout:
            raise ValueError("[PySDK Error] pre-split held-out set is empty")
        # Cheap leakage guard: the SDK no longer owns the split, so a train row that
        # also appears in held-out would leak into the final score.
        overlap = self._query_keys(train) & self._query_keys(heldout)
        if overlap:
            _logger.warning(
                "PreSplitDatasetSource: %d row(s) appear in BOTH train and held-out (leakage)",
                len(overlap),
            )
        train_ids = ["train-%s" % _row_id(r, i) for i, r in enumerate(train)]
        heldout_ids = ["heldout-%s" % _row_id(r, i) for i, r in enumerate(heldout)]
        if max_train is not None and len(train) > max_train:
            _logger.info(
                "PreSplitDatasetSource: capping train %d -> %d for APO (max_train)",
                len(train),
                max_train,
            )
            train = train[:max_train]
            train_ids = train_ids[:max_train]
        return PreparedData(
            train_rows=train,
            heldout_rows=heldout,
            train_version=self._handle(self.train, self.train_version, "train"),
            heldout_version=self._handle(self.heldout, self.heldout_version, "heldout"),
            train_ids=train_ids,
            heldout_ids=heldout_ids,
            seed=self.seed,
            versions_final=True,
        )


def _last_turn(row: Row, role: str) -> Optional[Any]:
    """The content of the row's last ``messages`` turn with ``role`` (None if none)."""
    content = None
    for message in row.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == role:
            content = message.get("content")
    return content


def messages_user_turn(row: Row) -> Any:
    """The user turn a ``messages`` row binds to a single-placeholder template."""
    turn = _last_turn(row, "user")
    return "" if turn is None else turn


def row_reference(row: Row, reference_field: str = "response") -> Optional[Any]:
    """The gold answer :func:`rows_to_apo_samples` sends as ``referenceResponse``.

    ``messages`` rows: ``reference_answer`` (Nova), else the assistant turn (OpenAI
    ``messages[]``). Other rows: the ``reference_field`` column. None when absent.
    """
    if "messages" in row:
        reference = row.get("reference_answer")
        return _last_turn(row, "assistant") if reference is None else reference
    return row.get(reference_field)


def rows_to_apo_samples(
    rows: List[Row],
    template_vars: List[str],
    query_field: str = "query",
    reference_field: str = "response",
) -> List[Dict[str, Any]]:
    """Convert dataset rows into APO ``evaluationSamples``.

    Binding (the preview contract):
      * single-variable template -> bind the one ``{{var}}`` to the row's
        ``query_field`` (so a ``{{ticket}}`` template reads ``row["query"]``);
      * multi-variable template -> bind each ``{{var}}`` to a row column of the
        same name (the dataset must carry those columns);
      * ``messages`` rows -> use the user turn as the single variable; the
        reference is ``reference_answer`` (Nova) or, absent that, the assistant
        turn (OpenAI ``messages[]``).
    ``referenceResponse`` is emitted only when a reference is present.
    """
    samples: List[Dict[str, Any]] = []
    for row in rows:
        if "messages" in row:
            key = template_vars[0] if template_vars else query_field
            input_variables = [{key: messages_user_turn(row)}]
        elif len(template_vars) > 1:
            input_variables = [{var: row.get(var, "")} for var in template_vars]
        else:
            key = template_vars[0] if template_vars else query_field
            input_variables = [{key: row.get(query_field, "")}]
        reference = row_reference(row, reference_field)

        sample: Dict[str, Any] = {"inputVariables": input_variables}
        if reference is not None:
            sample["referenceResponse"] = reference
        samples.append(sample)
    return samples


def dataset_source_from_config(config: Optional[Dict[str, Any]]) -> DatasetSource:
    """Rebuild a DatasetSource from a ``to_config`` descriptor (a step's ``config.json``)."""
    config = config or {"kind": "inline", "rows": []}
    kind = config.get("kind")
    if kind == "inline":
        return InlineDatasetSource(config.get("rows", []))
    if kind == "presplit":
        return PreSplitDatasetSource(
            train=config.get("train", []),
            heldout=config.get("heldout", []),
            train_version=config.get("train_version"),
            heldout_version=config.get("heldout_version"),
            seed=config.get("seed"),
            require_heldout=config.get("require_heldout", True),
        )
    raise ValueError("[PySDK Error] unknown dataset source kind: %r" % kind)


# --------------------------------------------------------------------------- #
# Dataset versioning (2.2): register a split as a project DataSet version so the
# held-out set is an immutable, citable lineage anchor (ARN to W3 / W4 lineage).
#
# Why a seam: offline tests/harness must not touch AWS, and the registry call is
# a real AI Registry hub import. ``StubDatasetRegistrar`` is the offline default;
# ``RegistryDatasetRegistrar`` writes the rows to S3 as JSONL and registers a
# DataSet version. ``DataSet.create`` defaults to ``dataset_file_format=CUSTOM``,
# which accepts our arbitrary {query,response} JSONL (skips the known-schema
# detector + the validation_role_arn requirement) and auto-versions on a repeat
# name -- so one ``create`` per run yields a new version of the project's split.
# --------------------------------------------------------------------------- #


class DatasetRegistrar(abc.ABC):
    """Registers a split's rows as a project DataSet version; returns its handle."""

    @abc.abstractmethod
    def register(self, name: str, rows: List[Row], ctx: Any) -> Optional[str]:
        """Register ``rows`` as a version of dataset ``name``; return its ARN/handle."""


class StubDatasetRegistrar(DatasetRegistrar):
    """Offline default: no AWS; returns a deterministic non-ARN handle."""

    def register(self, name, rows, ctx):
        """Log the registration and return a stub handle (``stub:dataset/<name>``)."""
        _logger.info("dataset(stub): would register %d rows as %r", len(rows or []), name)
        return "stub:dataset/%s" % name


class RegistryDatasetRegistrar(DatasetRegistrar):
    """Real: write the split rows to S3 as JSONL, then register an AI Registry ``DataSet`` version.

    The version uses the ``CUSTOM`` format. Returns ``<arn>:<version>``.

    ``boto3`` / the registry ``DataSet`` are imported lazily so the module stays
    import-light and offline. ``endpoint_url`` (optional) points the SageMaker Hub
    calls at a non-default control plane (e.g. the beta endpoint) via
    ``AWS_ENDPOINT_URL_SAGEMAKER``.
    """

    def __init__(self, region: Optional[str] = None, endpoint_url: Optional[str] = None):
        self.region = region
        self.endpoint_url = endpoint_url

    def register(self, name, rows, ctx):
        """Write the rows to S3 as JSONL and register them as an AI Registry ``DataSet`` version.

        Returns ``<arn>:<version>``.
        """
        import json as _json
        import os

        base = (getattr(ctx, "s3_base", None) or "").rstrip("/")
        if not base.startswith("s3://"):
            raise ValueError(
                "[PySDK Error] dataset versioning needs s3_base ('s3://bucket/prefix')"
            )
        region = self.region or getattr(ctx, "region", None) or "us-west-2"
        bucket, _, prefix = base[len("s3://") :].partition("/")
        run_id = getattr(ctx, "run_id", None) or "run"
        key = (
            "%s/datasets/%s/%s.jsonl" % (prefix.rstrip("/"), run_id, name)
            if prefix
            else "datasets/%s/%s.jsonl" % (run_id, name)
        )
        body = ("\n".join(_json.dumps(r) for r in (rows or [])) + "\n").encode() if rows else b""
        from .aws_clients import client

        client(ctx, "s3", region).put_object(Bucket=bucket, Key=key, Body=body)
        s3_uri = "s3://%s/%s" % (bucket, key)

        if self.endpoint_url:
            os.environ["AWS_ENDPOINT_URL_SAGEMAKER"] = self.endpoint_url
        try:
            # Absolute (robust to top-level / synthetic-parent import styles).
            from sagemaker.ai_registry.dataset import DataSet
        except ImportError:
            # In-container (pipeline/job) staging currently ships only
            # prompt_optimization; the AI Registry package may be absent. Fall back
            # to the S3 URI as the lineage handle (W4's documented S3 fallback)
            # rather than failing the run.
            _logger.warning(
                "dataset: sagemaker.ai_registry not importable here; recording the S3 "
                "URI as the dataset handle (no hub version) -> %s",
                s3_uri,
            )
            return s3_uri

        full = "%s-%s" % (getattr(ctx, "project_name", "proj"), name)
        # create() defaults dataset_file_format=CUSTOM (accepts JSONL) and auto-versions
        # when the name already exists, so one create per run is a new version.
        ds = DataSet.create(name=full, source=s3_uri)
        # ds.arn is the versioned hub-content ARN (ends in /<version>).
        _logger.info("dataset: registered %r -> %s", full, ds.arn)
        return ds.arn
