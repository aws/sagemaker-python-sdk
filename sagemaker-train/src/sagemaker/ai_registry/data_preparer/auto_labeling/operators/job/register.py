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
"""The Hub doors of an auto-labeling project: dataset references in, labeled output out.

The labeling job itself reads S3 only, so a project meets the AI Registry Hub at its
edges. This module is those edges, as functions:

* :func:`resolve_dataset_ref` turns a local path, an ``s3://`` URI or a DataSet ARN into
  the object the pipeline reads. A remote reference stops at the resolved S3 URI (one
  ``HeadObject`` for its ETag and size, so the caller can write a pointer) unless the
  caller asks for a download, which is for a client-readable seed or sample, never the
  corpus. :func:`corpus_ref_document` builds that pointer.
* :func:`register_labeled_output` uploads a labels file (and its reports) to a per-run S3
  prefix and imports a new version of the ``<name>-labeled`` DataSet, after a lineage
  guard that refuses to append onto an unrelated entry and a consent check so appending
  is always deliberate. After the uploads a Hub failure degrades (``hub_registered`` false,
  the S3 copy is the deliverable) instead of failing the run.

The dataset-transformation doors are :mod:`.dt_handoff`; the scratch versions a project
registers along the way are :mod:`._scratch`.

Every refusal is a :class:`~sagemaker.ai_registry.data_preparer.exceptions.DataPreparerOperatorError`
raised before any upload or import. Notes for the person running it (a Hub that was
unreachable, a register with no ``role_arn``, whose validation the Hub skips) go to this
module's logger. The HubContentDocument carries only the fields the Hub's v4 document
schema knows; provenance rides ``HubContentDescription`` and lowercase search keywords.
"""

from __future__ import absolute_import

import json
import logging
import re
import time
import uuid
from typing import Any, Dict, Optional, Tuple

from sagemaker.core.jumpstart.hub.utils import (
    get_info_from_hub_resource_arn,
)

from sagemaker.ai_registry.air_hub import AIRHub
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _digest
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import _s3
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.client import _NOT_FOUND_CODES

_log = logging.getLogger(__name__)

DOCUMENT_SCHEMA_VERSION = "4.0.0"
DATASET_FILE_FORMAT = "Custom"  # labeled JSONL; serializes to UNKNOWN on the wire enum

# Fields the service writes on its own registrations; a new version's document leaves them
# out. ``DatasetType`` is the labeling job's: ``ImportHubContent`` refuses a customer
# document that carries ``SyntheticDataGeneration`` ("Unknown Dataset type provided").
_SERVICE_FIELDS = ("ValidationManifest", "DatasetType")

# Provenance rides HubContentDescription, not the document: the Hub v4 document schema
# rejects unknown fields at import. The description allows any text up to 1023 chars and
# is returned by both describe and list. Search keywords forbid uppercase, so an ARN
# cannot be one.
_DESC_PREFIX = "auto-labeled"
# The HubContentDescription length limit of ImportHubContent.
_DESC_MAX_LENGTH = 1023
# The description fields that name the source dataset and the label-set digest.
_DESC_SOURCE_FIELD = "source"
_DESC_LABELS_FIELD = "labels-sha256"
# The marker of a version that promote_transform_output added from human corrections:
# the first word of its description, and one of its keywords. When the version it was
# built on started with _DESC_PREFIX (this module registered it), the promoted
# description starts with _PROMOTED_DESC_PREFIX and carries that version's
# _DESC_SOURCE_FIELD and _DESC_LABELS_FIELD.
_HUMAN_CORRECTED_MARKER = "human-corrected"
_PROMOTED_DESC_PREFIX = f"{_HUMAN_CORRECTED_MARKER}; {_DESC_PREFIX}"
_DESC_SOURCE_RE = re.compile(rf"{_DESC_SOURCE_FIELD}=([^;]+)")
_DESC_LABELS_RE = re.compile(rf"{_DESC_LABELS_FIELD}=([0-9a-f]+)")
_HUB_NAME_RE = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9])*$")


# ---------------------------------------------------------------------------
# clients (module-level, so tests stub them)
# ---------------------------------------------------------------------------


def _default_region():
    """The boto session's configured region, else ``us-west-2``."""
    return _s3.resolve_region(None)


def _sts_account(region):
    import boto3

    return boto3.client("sts", region_name=region).get_caller_identity()["Account"]


def _not_found(e):
    return e.response.get("Error", {}).get("Code", "") in _NOT_FOUND_CODES


def _sm_client(region):
    from sagemaker.core.utils.utils import SageMakerClient

    return SageMakerClient(region_name=region).sagemaker_client


# A short bounded backoff for the post-import ValidationManifest readback, for a
# manifest still IN_PROGRESS (or PENDING): with role_arn the Hub stamps IN_PROGRESS at
# import and settles it to COMPLETED or ERROR when the job ends. A manifest that stays
# non-final costs 4 DescribeHubContent calls and 14 s of waiting. SKIPPED is final at
# import when no ValidationRoleArn is sent, so it is never polled.
VALIDATION_POLL_SECONDS = (2, 4, 8)
# The longest JobStatus text echoed into a note, the log or the result. The status is
# read from a document the Hub stores, so an over-long or non-string value is cut.
_STATUS_ECHO_MAX = 64
# The longest exception message copied into a note or the log. A Hub or botocore error can
# carry a long body; the exception type and the first part of its message are enough.
_ERROR_ECHO_MAX = 200
# An ANSI escape: a control sequence (``ESC [ ... final byte``), or ``ESC`` and one character.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
# Line and tab breaks, which echoed text shows as one space, and every other control
# character (C0, DEL, C1, zero-width marks, and the bidirectional marks U+061C, U+200E,
# U+200F, U+202A-202E and the isolates U+2066-2069), which it drops.
_ECHO_BREAKS = re.compile(r"[\t\n\v\f\r\x1c-\x1f\x85\u2028\u2029]")
_ECHO_CONTROLS = re.compile(
    r"[\x00-\x08\x0e-\x1b\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)
# ValidationManifest.JobStatus values, compared case-insensitively. The Hub writes
# IN_PROGRESS, COMPLETED, ERROR and SKIPPED; the other names are the usual job-status
# spellings. A value in none of these sets is reported with a note, never as clean.
_VALIDATION_PENDING = frozenset({"PENDING", "IN_PROGRESS", "INPROGRESS"})
_VALIDATION_SKIPPED = frozenset({"SKIPPED"})
_VALIDATION_FAILED = frozenset({"ERROR", "FAILED", "FAILURE"})
_VALIDATION_CLEAN = frozenset({"COMPLETED", "SUCCEEDED", "SUCCESS"})
SKIPPED_NOTE = "validation skipped: no ValidationRoleArn"
# The note when role_arn was sent but the readback has no JobStatus, so an opted-in
# register never looks clean while its status is unknown.
NO_STATUS_NOTE = (
    "validation status not reported: no ValidationManifest JobStatus at readback; "
    "re-check the DataSet's ValidationManifest later"
)
# Logged once by a register with no role_arn, after the readback, when the manifest is
# SKIPPED or has no status; %s is the run's S3 prefix.
NO_ROLE_ARN_WARNING = (
    "No role_arn: the Hub does not validate a DataSet without a ValidationRoleArn. Pass "
    "role_arn= a role in this account that trusts the validation service and can read %s "
    "to validate."
)


def _manifest_from_reply(resp):
    """The ``ValidationManifest`` in a DescribeHubContent reply, or ``None``.

    The Hub keeps the manifest as a key of the ``HubContentDocument`` JSON string, where it
    writes it at import and when the validation job settles. ``DescribeHubContentResponse``
    has no ``ValidationManifest`` member, so boto3 would drop a top-level one. A reply with
    no document, a document that is not a string or not valid JSON, or one that is not a
    JSON object has no manifest.
    """
    doc = resp.get("HubContentDocument") if isinstance(resp, dict) else None
    if not isinstance(doc, str):
        return None
    try:
        doc = json.loads(doc)
    except ValueError:
        return None
    return doc.get("ValidationManifest") if isinstance(doc, dict) else None


def _capped_status(raw, limit=_STATUS_ECHO_MAX):
    """``raw`` as clean text of at most ``limit`` characters, ending in ``...`` when cut.

    A value that is not a string is its ``repr``. ANSI escape sequences are removed, each
    line or tab break becomes a space, any other control character is dropped, and
    surrounding whitespace is stripped, so the text can neither redraw a terminal nor
    start a second log line. A value whose ``repr`` raises (or recurses) is named by its
    type. The result is always an exact ``str``.
    """
    try:
        # str.__str__ copies a str subclass to a plain str without calling its methods.
        text = str.__str__(raw) if issubclass(type(raw), str) else str.__str__(repr(raw))
    except Exception:  # noqa: BLE001 - a hostile __repr__ (also RecursionError) must not escape
        text = type(raw).__name__
    text = _ECHO_CONTROLS.sub("", _ECHO_BREAKS.sub(" ", _ANSI_ESCAPE.sub("", text))).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _error_text(error):
    """``Type: message`` for an exception, with the message capped at ``_ERROR_ECHO_MAX``.

    The message comes from a service reply, so it is cleaned and cut as a status is. An
    exception whose ``str()`` itself raises is named by its type alone.
    """
    try:
        message = str(error)
    except Exception:  # noqa: BLE001 - a hostile __str__ must not break the readback
        message = ""
    message = _capped_status(message, _ERROR_ECHO_MAX)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _checked_role(role_arn, extra_doc):
    """Return ``(role_arn, effective_role)`` after checking the caller's role, or raise.

    ``role_arn`` must be ``None`` or a non-empty string; so must a ``ValidationRoleArn`` in
    ``extra_doc`` when ``role_arn`` is ``None``. Types are read with ``type()`` and strings
    handled with ``str`` methods called on the value itself, so neither a ``__class__``
    property, nor an overridden ``strip``, ``__str__`` or ``__getattribute__`` can change
    what is checked or sent. A ``role_arn`` that is a ``str`` subclass is returned as an
    exact, stripped ``str``. Any error from hostile input raises
    :class:`DataPreparerOperatorError`, so the caller can check it before anything is
    uploaded.
    """
    effective_role = role_arn
    try:
        if role_arn is not None and issubclass(type(role_arn), str):
            role_arn = effective_role = str.__str__(str.strip(role_arn))
        if effective_role is None and issubclass(type(extra_doc), dict):
            effective_role = dict.get(extra_doc, "ValidationRoleArn")
        valid = effective_role is None or (
            issubclass(type(effective_role), str) and bool(str.strip(effective_role))
        )
    except Exception:  # noqa: BLE001 - hostile input (also RecursionError) must not escape
        valid = False
    if not valid:
        raise DataPreparerOperatorError(
            "role_arn must be None or a non-empty IAM role ARN string, got "
            f"{_capped_status(effective_role)!r} (nothing was uploaded)"
        )
    return role_arn, effective_role


def _read_validation_status(
    sm,
    hub,
    content_name,
    version,
    sleep=time.sleep,
    polls=VALIDATION_POLL_SECONDS,
    role_sent=False,
):
    """Return the content's real ``ValidationManifest.JobStatus`` after import: ``(status, note)``.

    The manifest is read from the ``HubContentDocument`` JSON of each DescribeHubContent
    reply (:func:`_manifest_from_reply`). Keyed on the actual status the service wrote and
    compared case-insensitively;
    ``status`` is returned as the service spelled it.
    ``SKIPPED`` is final at import and returns at once with a "validation skipped" note
    (one ``DescribeHubContent`` call, no wait). A non-final status (``PENDING`` /
    ``IN_PROGRESS``) is polled with the ``polls`` backoff, then returned with a "not
    final yet" note: by default up to 14 s and 4 calls. ``ERROR`` / ``FAILED`` returns a
    note naming the role cause; a status in no known set returns an "unrecognized"
    note. No manifest (or no readable document), a manifest that is not a mapping, or no
    ``JobStatus`` is unknown and not polled: ``(None, None)``, or
    ``(None, NO_STATUS_NOTE)`` when ``role_sent``.
    ``JobStatus`` is returned and echoed as a string of at most 64 characters (a longer
    or non-string value is cut and reported as unrecognized), without ANSI escapes or
    control characters. A failed read is noted as the exception type and the first 200
    characters of its message.
    ``version=None`` reads the latest version (``HubContentVersion`` is omitted).
    ``role_sent`` says whether the document carried a ``ValidationRoleArn``; it changes
    the wording of the notes, and gives an unknown status a note.
    """
    kwargs = {"HubName": hub, "HubContentType": "DataSet", "HubContentName": content_name}
    if version is not None:
        kwargs["HubContentVersion"] = version
    raw = None
    for i in range(len(polls) + 1):
        try:
            resp = sm.describe_hub_content(**kwargs)
        except Exception as e:  # noqa: BLE001 - readback is advisory
            return None, f"could not read the ValidationManifest ({_error_text(e)})"
        manifest = _manifest_from_reply(resp)
        raw = manifest.get("JobStatus") if isinstance(manifest, dict) else None
        if raw is None:
            # No manifest status in the document (not populated, or no readable
            # document): report it as unknown without polling. With a role sent, say so,
            # so an opted-in register never looks clean.
            return None, (NO_STATUS_NOTE if role_sent else None)
        raw = _capped_status(raw)  # a non-string or long value is never a known status
        status = raw.strip().upper()
        if status in _VALIDATION_PENDING and i < len(polls):
            sleep(polls[i])
            continue
        return raw, _validation_note(raw, status, role_sent)
    return raw, None


def _validation_note(raw, status, role_sent=False):
    """Return the note for a final readback of ``raw`` (``status`` is it upper-cased)."""
    if status in _VALIDATION_SKIPPED:
        if not role_sent:
            return SKIPPED_NOTE
        return (
            f"validation skipped although ValidationRoleArn was sent (JobStatus {raw!r}); "
            "the Hub also skips a hub with a customer managed key or a document with "
            "no data location"
        )
    if status in _VALIDATION_PENDING:
        return (
            f"the ValidationManifest JobStatus is {raw!r} at readback (not final "
            "yet); re-check the DataSet's ValidationManifest later"
        )
    if status in _VALIDATION_FAILED:
        cause = (
            "the job ran under role_arn (sent as ValidationRoleArn), which must trust the "
            "validation service and be able to read the labels' S3 location"
            if role_sent
            else "no ValidationRoleArn was sent; pass role_arn (sent as ValidationRoleArn) "
            "with a role in this account that trusts the validation service and can "
            "read the labels' S3 location"
        )
        return (
            f"the DataSet's ValidationManifest shows JobStatus {raw!r}: the data-quality "
            f"validation job failed; {cause}. See the manifest's FailureReason; the "
            "labeled data itself is unaffected"
        )
    if status not in _VALIDATION_CLEAN:
        return (
            f"unrecognized ValidationManifest JobStatus {raw!r}; check the DataSet's "
            "ValidationManifest before relying on it"
        )
    return None


def ai_registry_hub_name(account_id, region):
    """The account's default AI Registry hub, where a job with no ``HubName`` registers.

    :meth:`~sagemaker.ai_registry.air_hub.AIRHub.hub_name_for`, with the arguments in the
    order the labeling operators pass them.
    """
    return AIRHub.hub_name_for(region, account_id)


def existing_datasets(names, region, hub_name=None):
    """The DataSets among ``names`` that already exist in the hub the job registers into.

    Hub finalization adds a version to an existing name, so a corpus run whose dataset
    name or review dataset name is taken would put its rows on another DataSet as its
    latest version. A hub that does not exist yet holds nothing.

    Returns:
        ``[{name, hub, version, arn}]``.
    """
    import boto3

    sm = _sm_client(region)
    hub = hub_name or ai_registry_hub_name(
        boto3.client("sts", region_name=region).get_caller_identity()["Account"], region
    )
    found = []
    for name in dict.fromkeys(n for n in names if n):
        try:
            resp = sm.describe_hub_content(
                HubName=hub, HubContentType="DataSet", HubContentName=name
            )
        except Exception as e:  # noqa: BLE001 - only "not found" means the name is free
            code = (
                getattr(e, "response", {}).get("Error", {}).get("Code", "")
                if hasattr(e, "response")
                else ""
            )
            if (
                code in ("ResourceNotFound", "ResourceNotFoundException")
                or "ResourceNotFound" in f"{type(e).__name__} {e}"
            ):
                continue
            raise
        found.append(
            {
                "name": name,
                "hub": hub,
                "version": resp.get("HubContentVersion"),
                "arn": resp.get("HubContentArn"),
            }
        )
    return found


def delete_hub_content_version(arn, region=None):
    """Delete one DataSet version from the Hub (scratch cleanup).

    The catalog entry goes, the S3 files stay. The ARN must carry the version: a name
    alone could delete another run's entry.

    Raises:
        DataPreparerOperatorError: Not a DataSet ARN, or no version.
    """
    hub, ctype, name, version, arn_region = parse_hub_content_arn(arn)
    if ctype != "DataSet":
        raise DataPreparerOperatorError(f"{arn} is not a DataSet ARN")
    if not version:
        raise DataPreparerOperatorError(
            f"{arn} has no version; cleanup deletes one version, never a name"
        )
    _sm_client(region or arn_region).delete_hub_content(
        HubName=hub, HubContentType="DataSet", HubContentName=name, HubContentVersion=version
    )
    return {"deleted": arn, "hub": hub, "name": name, "version": version}


# ---------------------------------------------------------------------------
# hub-content ARNs
# ---------------------------------------------------------------------------


def _parse_hub_content_arn_info(arn: str):
    """Normalize a hub-content ARN and return its parsed fields.

    Applies the versionless trailing-slash heuristic — a hub-content ARN with
    exactly three ``/`` segments (no version) needs a trailing ``/`` appended
    before the core regex can match it — then delegates to sagemaker-core's
    shared parser.  Returns ``None`` when the input does not match.
    """
    text = arn or ""
    if ":hub-content/" in text and text.count("/") == 3:
        text += "/"
    return get_info_from_hub_resource_arn(text)


def parse_hub_content_arn(arn: str) -> Tuple[str, str, str, Optional[str], str]:
    """``(hub, type, name, version or None, region)`` of a Hub content ARN.

    Delegates to sagemaker-core's shared hub-ARN parser rather than splitting on ``/``
    here, so the accepted shape stays in one place:
    ``arn:{partition}:sagemaker:{region}:{account}:hub-content/{hub}/{type}/{name}[/{version}]``.
    That parser expects the version segment, so an ARN without one is read with an
    empty version appended.

    Raises:
        DataPreparerOperatorError: Not a hub-content ARN.
    """
    info = _parse_hub_content_arn_info(arn)
    if (
        info is None
        or not info.hub_content_name
        or not info.hub_content_type
        or "/" in (info.hub_content_version or "")
    ):
        raise DataPreparerOperatorError(f"not a hub-content ARN: {arn!r}")
    return (
        info.hub_name,
        info.hub_content_type,
        info.hub_content_name,
        info.hub_content_version or None,
        info.region,
    )


def parse_dataset_arn(ref):
    """Split a DataSet HubContent ARN.

    HubContent ARNs are region-scoped, so the ARN's own region is the one to resolve it in.

    Args:
        ref: ``arn:aws:sagemaker:<region>:<account>:hub-content/<hub>/DataSet/<name>[/<version>]``.

    Returns:
        ``(hub, name, version or None, region)``.

    Raises:
        DataPreparerOperatorError: Not a hub-content ARN, or not a DataSet one.

    Note:
        The returned ``hub`` is a bare ``HubName``.  Passing it directly to
        ``DescribeHubContent`` resolves it in the **caller's** account, so a
        cross-account source ARN would hit the wrong hub — the same defect fixed
        in :func:`resolve_dataset_ref` and ``dt_handoff.dt_view`` via
        :func:`hub_arn_from_dataset_arn`.  Call sites in ``dt_handoff.py`` that
        still pass the bare name are knowingly unaddressed pending the owning
        team's decision.
    """
    hub, ctype, name, version, region = parse_hub_content_arn(ref)
    if ctype != "DataSet":
        raise DataPreparerOperatorError(f"hub-content type is {ctype!r}, expected DataSet: {ref}")
    return hub, name, version, region


def hub_arn_from_dataset_arn(arn: str) -> str:
    """The fully-qualified hub ARN for a hub-content ARN.

    Built directly from the ARN's own partition, region and account, never from
    the session or a default.  ``DescribeHubContent`` accepts either a hub name
    or a hub ARN in ``HubName``; passing the ARN ensures a cross-account DataSet
    resolves against the ARN's hub, not a same-named hub in the caller's account.

    The shared helper ``construct_hub_arn_from_name`` is intentionally not used
    here: it derives the partition from the region via ``aws_partition()``, which
    may not round-trip for a cross-partition ARN (e.g. ``aws-cn`` or ``aws-iso``).

    Args:
        arn: A hub-content ARN
            (``arn:{partition}:sagemaker:{region}:{account}:hub-content/{hub}/...``).

    Returns:
        ``arn:{partition}:sagemaker:{region}:{account}:hub/{hub}``.

    Raises:
        DataPreparerOperatorError: Not a hub-content ARN.
    """
    info = _parse_hub_content_arn_info(arn)
    if info is None or not info.hub_name:
        raise DataPreparerOperatorError(f"not a hub-content ARN: {arn!r}")
    return f"arn:{info.partition}:sagemaker:{info.region}:{info.account_id}:hub/{info.hub_name}"


def _s3_from_document(doc):
    """The dataset's S3 location from a HubContentDocument (URI or bucket+prefix)."""
    if doc.get("DatasetS3Uri"):
        return doc["DatasetS3Uri"]
    if doc.get("DatasetS3Bucket"):
        prefix = (doc.get("DatasetS3Prefix") or "").strip("/")
        return f"s3://{doc['DatasetS3Bucket']}/{prefix}"
    raise DataPreparerOperatorError(
        "HubContentDocument has neither DatasetS3Uri nor DatasetS3Bucket"
    )


def resolve_dataset_ref(ref, out_path, region, download=False):
    """Resolve a local path, an ``s3://`` URI or a DataSet ARN to what the pipeline reads.

    A local ``ref`` is copied to ``out_path``. A remote one stops at the resolved S3 URI,
    with the object's ETag and size from one ``HeadObject``, so the caller writes a
    pointer (:func:`corpus_ref_document`) and the corpus stays in the bucket; with
    ``download`` it is downloaded to ``out_path`` instead, which is for a client-readable
    seed or sample, never the corpus. An ARN is resolved in its own region, whatever
    ``region`` says: HubContent ARNs are region-scoped.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register

        provenance = register.resolve_dataset_ref(
            "arn:aws:sagemaker:us-west-2:123456789012:hub-content/H/DataSet/tickets", out_path=None, region="us-west-2"
        )
        pointer = register.corpus_ref_document(provenance)  # corpus.ref.json: the corpus stays in the bucket

    Args:
        ref: A local path, ``s3://bucket/key.jsonl`` (or a prefix holding one ``.jsonl``),
            or a DataSet HubContent ARN, version-pinned or not.
        out_path: Where a local copy or a download lands; unused for a remote ``ref``
            without ``download``.
        region: The region for an ``s3://`` ``ref``.
        download: Download a remote ``ref`` to ``out_path``.

    Returns:
        The provenance: ``{}`` for a local ``ref``; ``{"resolved_s3_uri"}`` plus ``etag`` and
        ``size`` (when not downloading) for an ``s3://`` one; for an ARN also
        ``source_arn``, ``source_name``, ``resolved_version`` and ``dataset_file_format``.

    Raises:
        DataPreparerOperatorError: A bad ARN, a document without an S3 location, or a
            prefix that does not hold exactly one ``.jsonl``.
    """
    provenance: Dict[str, Any] = {}
    if ref.startswith("arn:"):
        hub, name, version, arn_region = parse_dataset_arn(ref)
        region = arn_region
        kwargs = dict(
            HubName=hub_arn_from_dataset_arn(ref), HubContentType="DataSet", HubContentName=name
        )
        if version:
            kwargs["HubContentVersion"] = version
        resp = _sm_client(region).describe_hub_content(**kwargs)
        doc = json.loads(resp["HubContentDocument"])
        s3_uri = _s3.resolve_object(_s3_from_document(doc), region)
        provenance = {
            "source_arn": ref,
            "source_name": name,
            "resolved_version": resp.get("HubContentVersion", version),
            "dataset_file_format": doc.get("DatasetFileFormat"),
            "resolved_s3_uri": s3_uri,
        }
        ref = s3_uri
    if ref.startswith("s3://"):
        resolved = _s3.resolve_object(ref, region)
        bucket, key = _s3.split_s3_uri(resolved)
        provenance.setdefault("resolved_s3_uri", f"s3://{bucket}/{key}")
        if not download:
            provenance.update(_s3.head_object(resolved, region))
            return provenance
        _s3.s3_client(region).download_file(bucket, key, str(out_path))
        return provenance
    with open(ref, "rb") as src, open(out_path, "wb") as dst:
        dst.write(src.read())
    return provenance


def corpus_ref_document(provenance, resolved_at=None):
    """The ``corpus.ref.json`` pointer a resolve without download leaves in place of the body.

    Args:
        provenance: :func:`resolve_dataset_ref`'s return value for a remote reference.
        resolved_at: The pointer's timestamp (``%Y-%m-%dT%H:%M:%SZ``); now when ``None``.

    Returns:
        ``{"source_s3_uri", "etag", "size", "hub_arn", "hub_version", "resolved_at"}``.
    """
    return {
        "source_s3_uri": provenance.get("resolved_s3_uri"),
        "etag": provenance.get("etag"),
        "size": provenance.get("size"),
        "hub_arn": provenance.get("source_arn"),
        "hub_version": provenance.get("resolved_version"),
        "resolved_at": resolved_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ---------------------------------------------------------------------------
# register (output edge)
# ---------------------------------------------------------------------------


def _canonical_ai_registry_hub_name(account_id, region):
    """The account's AI Registry hub name (the same derivation as data-quality's)."""
    return ai_registry_hub_name(account_id, region)


def _resolve_or_create_hub(client, account_id, region, override=None):
    """The hub to import into: the override (must exist) or the canonical one, created if missing."""
    from botocore.exceptions import ClientError

    if override:
        try:
            client.describe_hub(HubName=override)
        except ClientError as e:
            if _not_found(e):
                # A config error, not a transient Hub problem: fail before any upload.
                raise DataPreparerOperatorError(
                    f"Hub '{override}' not found. Create it first, or drop the "
                    f"override to use the canonical AiRegistry hub."
                ) from e
            raise
        return override
    canonical = _canonical_ai_registry_hub_name(account_id, region)
    try:
        client.describe_hub(HubName=canonical)
        return canonical
    except ClientError as e:
        if not _not_found(e):
            raise
    display = AIRHub.hub_display_name_for(region, account_id)
    client.create_hub(
        HubName=canonical,
        HubDescription=display,
        HubDisplayName=display,
        HubSearchKeywords=["AiRegistry"],
    )
    return canonical


def _label_set_digest(label_set):
    """A short stable digest of a label set for lineage comparison (12 hex chars)."""
    return _digest.sha256_json(sorted(label_set))[:12]


def _build_description(source_arn, label_digest, run_id):
    parts = [_DESC_PREFIX]
    if source_arn:
        parts.append(f"{_DESC_SOURCE_FIELD}={source_arn}")
    if label_digest:
        parts.append(f"{_DESC_LABELS_FIELD}={label_digest}")
    parts.append(f"run-id={run_id}")
    return "; ".join(parts)[:_DESC_MAX_LENGTH]


def _normalize_source(arn):
    """A version-insensitive identity of a source dataset.

    ``hub/name`` for a hub-content ARN (a re-label of the same dataset resolved at another
    version is the same lineage), the raw string otherwise.
    """
    if not arn:
        return arn
    try:
        hub, name, _version, _region = parse_dataset_arn(arn)
        return f"{hub}/{name}"
    except ValueError:
        return arn


def _append_guard(client, hub, content_name, source_arn, label_digest):
    """The lineage check before appending to an existing content name.

    Its latest version's description must start with the auto-labeled marker, or with
    ``human-corrected; auto-labeled`` for a version promote_transform_output added on top of
    one, and carry the same source and the same label-set digest when both are known.

    Returns:
        ``("new", None)`` or ``("append", <latest version>)``.
    """
    from botocore.exceptions import ClientError

    try:
        resp = client.describe_hub_content(
            HubName=hub, HubContentType="DataSet", HubContentName=content_name
        )
    except ClientError as e:
        if _not_found(e):
            return "new", None
        raise
    desc = resp.get("HubContentDescription") or ""
    if not desc.startswith((_DESC_PREFIX, _PROMOTED_DESC_PREFIX)):
        raise DataPreparerOperatorError(
            f"'{content_name}' already exists but was not registered by this "
            f"skill (no auto-labeled provenance marker); registering this run "
            f"there would append onto an unrelated dataset. Use a different --name."
        )
    m = _DESC_SOURCE_RE.search(desc)
    prior_source = m.group(1).strip() if m else None
    m = _DESC_LABELS_RE.search(desc)
    prior_digest = m.group(1) if m else None
    if (
        source_arn
        and prior_source
        and _normalize_source(source_arn) != _normalize_source(prior_source)
    ):
        raise DataPreparerOperatorError(
            f"'{content_name}' already exists with a different source dataset "
            f"({prior_source}); registering this run there would append a "
            f"wrong-lineage version. Use a different --name."
        )
    if label_digest and prior_digest and label_digest != prior_digest:
        raise DataPreparerOperatorError(
            f"'{content_name}' already exists with a different label set "
            f"(digest {prior_digest}); use a different --name."
        )
    return "append", resp.get("HubContentVersion")


def _require_append_consent(verdict, prior_version, content_name, allow_append):
    """Appending is deliberate: even with matching lineage the caller must opt in."""
    if verdict == "append" and not allow_append:
        raise DataPreparerOperatorError(
            f"'{content_name}' already exists (latest version {prior_version}) "
            f"with matching lineage. Confirm with the user whether this run "
            f"should be a new version of that dataset -- if yes, re-run with "
            f"--append; if it should be a separate dataset, pick a different "
            f"--name."
        )


def _validate_content_name(name):
    """``<name>-labeled``, or a refusal with a suggested name (never a silent rename)."""
    content_name = f"{name}-labeled"
    if _HUB_NAME_RE.match(content_name):
        return content_name
    suggestion = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    raise DataPreparerOperatorError(
        f"name '{name}' would produce Hub content name '{content_name}', which "
        f"violates the Hub naming pattern (alphanumerics and hyphens only). "
        f"Confirm a valid name with the user -- e.g. --name {suggestion}"
    )


def _validate_hub_name(name):
    """A Hub content name: 1 to 63 letters, digits and hyphens, starting and ending with one."""
    if len(name) > 63 or not _HUB_NAME_RE.match(name):
        raise DataPreparerOperatorError(
            f"'{name}' is not a valid Hub content name (1 to 63 letters, "
            f"digits and hyphens, starting and ending with a letter or digit)"
        )


def register_labeled_output(  # pylint: disable=too-many-locals,too-many-arguments,too-many-branches,too-many-statements
    *,
    labels_path,
    name,
    s3_prefix,
    region,
    report_path=None,
    report_html_path=None,
    provenance=None,
    label_set=None,
    hub_name_override=None,
    run_id=None,
    extra_doc=None,
    allow_append=False,
    role_arn=None,
):
    """Upload labeled rows to a per-run S3 prefix and import them as ``<name>-labeled``.

    The order is the safety rail. First the lineage guard and the consent check, with
    nothing uploaded yet: an existing ``<name>-labeled`` must carry this module's
    provenance marker, the same source and label set, and ``allow_append`` must be set.
    Then the bytes, under ``<s3_prefix>/labeled/<name>/<run_id>/`` so a re-registration
    never overwrites a prior version's files. Then the import, with the version omitted
    (the service increments). A Hub failure after the uploads, or a Hub the guard could
    not reach, gives ``hub_registered`` false with ``hub_error``: the S3 copy is the
    deliverable, and a version whose lineage was never verified is not appended.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import register

        res = register.register_labeled_output(
            labels_path="proj/labels.jsonl", name="tickets", s3_prefix="s3://bucket/prefix",
            region="us-west-2", label_set=["TP", "FP"], run_id="r-01",
        )
        res["dataset_arn"] if res["hub_registered"] else res["hub_error"]

    Args:
        labels_path: The local ``labels.jsonl``.
        name: The dataset's base name (from the conversation, not a file name).
        s3_prefix: ``s3://bucket/prefix`` for the outputs.
        region: The region.
        report_path: The local ``held_out_report.json``, uploaded alongside.
        report_html_path: The local ``report.html``; when given, the document's
            ``ValidationReportS3Uri`` points at it rather than the JSON.
        provenance: :func:`resolve_dataset_ref`'s dict for the input (its ``source_arn``
            is the lineage).
        label_set: The label names; their digest is part of the lineage.
        hub_name_override: A hub to import into instead of the account's canonical one;
            it must exist.
        run_id: The run's id; a timestamp plus a random suffix when ``None``.
        extra_doc: Further HubContentDocument fields (v4 schema only).
        allow_append: Consent to add a version to an existing ``<name>-labeled``.
        role_arn: An IAM role ARN (surrounding whitespace is removed) sent as the
            HubContentDocument's ``ValidationRoleArn``
            (as ``AIRDataSet`` sends ``validation_role_arn``), which opts the import in
            to the Hub's data-quality validation under that role. It must be in the
            caller's account, trust the validation service and be able to read the
            labels' S3 location. register
            sends ``DatasetFileFormat`` ``Custom``, which the Hub says it cannot validate
            without a caller-provided validator, so the result of validation with
            ``role_arn`` is untested. A hub owned by another account refuses any
            ``ValidationRoleArn`` with a ValidationException, which becomes
            ``hub_error``, as does a role in another account. ``None`` (the default),
            with no ``ValidationRoleArn`` in ``extra_doc`` (or one that is ``None``), sends the document unchanged
            and the Hub stamps the manifest ``SKIPPED``; one warning is logged after the
            readback when the manifest is ``SKIPPED`` or has no status. The import itself always runs under the ambient
            credentials, and no warning depends on the caller's role.

    Returns:
        ``{"labels_s3_uri", "report_s3_uri", "report_json_s3_uri", "report_html_s3_uri",
        "run_id", "hub_registered"}`` plus, when registered, ``hub_name``, ``content_name``,
        ``dataset_arn``, ``validation_status`` (the content's real
        ``ValidationManifest.JobStatus``) and, when not clean, ``validation_note``;
        otherwise ``hub_error``. ``hub_registered`` stays true when the manifest shows
        ``ERROR``, since the content is registered; ``validation_status`` and
        ``validation_note`` are the signal. A ``SKIPPED`` manifest returns at once;
        with ``role_arn`` the readback may wait up to 14 s while it is ``IN_PROGRESS``.

    Raises:
        DataPreparerOperatorError: An invalid name, a ``role_arn`` that is neither
            ``None`` nor a non-empty string (an empty ``ValidationRoleArn`` in
            ``extra_doc`` is refused the same way), a missing override hub, a lineage
            mismatch, or an append without consent; nothing was uploaded.
    """
    provenance = provenance or {}
    run_id = run_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    content_name = _validate_content_name(name)
    # The role sent as ValidationRoleArn: role_arn, else one the caller put in extra_doc.
    role_arn, effective_role = _checked_role(role_arn, extra_doc)
    label_digest = _label_set_digest(label_set) if label_set else None
    source_arn = provenance.get("source_arn")

    # 0) the lineage check, before any upload; an unreachable Hub skips registration.
    sm = hub = None
    precheck_error = None
    try:
        sm = _sm_client(region)
        hub = _resolve_or_create_hub(sm, _sts_account(region), region, hub_name_override)
        verdict, prior_version = _append_guard(sm, hub, content_name, source_arn, label_digest)
        _require_append_consent(verdict, prior_version, content_name, allow_append)
    except ValueError as e:
        raise DataPreparerOperatorError(f"{e} (nothing was uploaded)") from None
    except Exception as e:  # noqa: BLE001 - Hub is best-effort until after S3
        precheck_error = _error_text(e)
        sm = hub = None

    # 1) bytes first: per-run prefix so a re-register never overwrites a prior version
    base = s3_prefix.rstrip("/") + f"/labeled/{name}/{run_id}"
    labels_uri = base + "/labels.jsonl"
    _s3.upload_file(labels_path, labels_uri, region)
    report_json_uri = None
    if report_path:
        report_json_uri = base + "/held_out_report.json"
        _s3.upload_file(report_path, report_json_uri, region)
    report_html_uri = None
    if report_html_path:
        report_html_uri = base + "/report.html"
        _s3.upload_file(report_html_path, report_html_uri, region)
    report_uri = report_html_uri or report_json_uri  # HTML preferred for the pointer
    result: Dict[str, Any] = {
        "labels_s3_uri": labels_uri,
        "report_s3_uri": report_uri,
        "report_json_s3_uri": report_json_uri,
        "report_html_s3_uri": report_html_uri,
        "run_id": run_id,
        "hub_registered": False,
    }

    # 2) Hub registration, only with a guard that was actually evaluated.
    def _skip_registration(reason):
        # Nested: closes over result and labels_uri, keeping all three skip paths
        # identical by construction so a future fourth cannot drift.
        result["hub_error"] = reason
        _log.warning("labeled data is in S3 (%s) but %s", labels_uri, reason)
        return result

    if sm is None or hub is None:
        return _skip_registration(
            f"Hub unreachable during the lineage pre-check ({precheck_error}); "
            f"registration skipped -- never appending an unverified version. "
            f"Re-run register once the Hub is reachable."
        )
    try:
        bucket, key = _s3.split_s3_uri(labels_uri)
        document = {
            "DatasetFileFormat": DATASET_FILE_FORMAT,
            "DatasetS3Bucket": bucket,
            "DatasetS3Prefix": key.rsplit("/", 1)[0],
            "DatasetS3Uri": labels_uri,
        }
        if report_uri:
            document["ValidationReportS3Uri"] = report_uri
        document.update(extra_doc or {})
        # A ValidationRoleArn of None in extra_doc means no role, as role_arn=None does:
        # send no null.
        if document.get("ValidationRoleArn") is None:
            document.pop("ValidationRoleArn", None)
        # Emit ValidationRoleArn when supplied, as AIRDataSet does; absence signals
        # opt-out to the Hub, which then stamps the manifest SKIPPED.
        if role_arn is not None:
            document["ValidationRoleArn"] = role_arn
        keywords = ["auto-labeled"]
        if label_digest:
            keywords.append(f"labels-sha256:{label_digest}")
        if source_arn:
            keywords.append(
                f"source-name:{provenance.get('source_name', '').lower()}"
                if provenance.get("source_name")
                else "source:hub-dataset"
            )
        # TOCTOU re-verify: re-run the guard immediately before the import.  A
        # concurrent writer can add a version to the same Hub content in the window
        # between the initial pre-check (step 0) and here.  The S3 bytes are already
        # under a per-run prefix (base includes run_id) so nothing is lost on a skip.
        try:
            fresh_verdict, fresh_version = _append_guard(
                sm, hub, content_name, source_arn, label_digest
            )
        except Exception as e:  # noqa: BLE001
            return _skip_registration(
                f"Hub content could not be re-verified before import "
                f"({_error_text(e)}); registration skipped rather than "
                f"append an unverified version. Re-run register; the labeled data "
                f"is already in S3 and no data was lost."
            )
        if fresh_version != prior_version or fresh_verdict != verdict:
            return _skip_registration(
                f"Hub content '{content_name}' changed while the bytes were uploading "
                f"(version was {prior_version!r}, now {fresh_version!r}); "
                f"registration skipped rather than append an unverified version -- "
                f"never appending an unverified version. Re-run register; "
                f"the labeled data is already in S3 and no data was lost."
            )
        arn = sm.import_hub_content(
            HubName=hub,
            HubContentName=content_name,
            HubContentType="DataSet",
            DocumentSchemaVersion=DOCUMENT_SCHEMA_VERSION,
            HubContentDescription=_build_description(source_arn, label_digest, run_id),
            HubContentSearchKeywords=keywords[:50],
            HubContentDocument=json.dumps(document),
        )[
            "HubContentArn"
        ]  # HubContentVersion omitted -> service auto-increments
        result.update(
            {
                "hub_registered": True,
                "hub_name": hub,
                "content_name": content_name,
                "dataset_arn": arn,
            }
        )
        # Read the real ValidationManifest status back, keyed on what the service wrote,
        # so an ERROR manifest is reported rather than a success. Advisory: a readback
        # failure does not undo a successful import.
        try:
            _, _, _, new_version, _ = parse_hub_content_arn(arn)
        except DataPreparerOperatorError:
            new_version = None
        try:
            validation_status, validation_note = _read_validation_status(
                sm, hub, content_name, new_version, role_sent=effective_role is not None
            )
        except Exception as e:  # noqa: BLE001 - readback is advisory; the import succeeded
            validation_status = None
            validation_note = f"could not read the ValidationManifest ({_error_text(e)})"
        result["validation_status"] = validation_status
        if validation_note:
            result["validation_note"] = validation_note
        # One warning per register. Without role_arn, the role_arn lever is logged only
        # for a SKIPPED manifest, or for a readback that found no status and has no note.
        # A clean status (COMPLETED) logs nothing; any note (a failed readback, or an
        # ERROR note that already names role_arn) is logged as it is, so the log never
        # contradicts the manifest.
        skipped = str(validation_status).strip().upper() in _VALIDATION_SKIPPED
        no_status = validation_status is None and validation_note is None
        if effective_role is None and (skipped or no_status):
            _log.warning(NO_ROLE_ARN_WARNING, base + "/")
        elif validation_note:
            # The ARN (it carries the account id) is in result["dataset_arn"], not the log.
            _log.warning("DataSet registered, but %s", validation_note)
    except Exception as e:  # noqa: BLE001 - degradation contract: Hub is best-effort
        result["hub_error"] = _error_text(e)
        _log.warning(
            "labeled data is in S3 (%s) but Hub registration failed: %s",
            labels_uri,
            result["hub_error"],
        )
    return result
