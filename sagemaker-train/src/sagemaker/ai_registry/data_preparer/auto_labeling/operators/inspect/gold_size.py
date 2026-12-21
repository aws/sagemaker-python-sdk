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
"""Count the independent gold rows of an image job before it is sent.

The count says whether that many gold rows can certify the job's target.

Opt-in and label-free. :func:`check_gold_size` takes a prepared round
(:func:`~sagemaker.ai_registry.data_preparer.auto_labeling.operators.job.round.prepare_round`
with ``image_field``) and calls no labeling model. It reads each gold row's image files
from ``ImageField.S3Prefix``, embeds each distinct file once with the job's image embedding
model (``ImageEmbedding.ModelId``, else ``amazon.titan-embed-image-v1``), and joins rows into
groups by the labeling container's own rule (``labeling.folds.build_groups``): rows that
share a file's bytes (SHA-256), rows that share an ``ImageEmbedding.GroupField`` value, and
rows whose images form a near-copy pair (cosine 0.999 or more, or each image with its
nearest other image at cosine 0.98 or more). A group counts as one independent gold row.
It never reads a gold label.

The rows needed come from the container's certificate (``finalizer.select_risk_cutoff``):
the one-sided 95% Clopper-Pearson lower bound, its 5% split over the cutoff grid (at most
10 cutoffs), and at least 40 kept rows for an image job. The smallest kept-row count that
can clear ``Scoring.Target`` is the count whose bound clears it when every kept row is
right: 51 at 0.90, 104 at 0.95 and 174 at 0.97 with 10 cutoffs. That count is a floor:
a wrong row, or a cutoff that keeps only part of the gold rows, needs more.
"""

from __future__ import absolute_import

import base64
import hashlib
import io
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from sagemaker.ai_registry.data_preparer._operator_result import OperatorResult
from sagemaker.ai_registry.data_preparer.auto_labeling.shapes import (
    EXPERIMENTAL_NOTE,
    EXPERIMENTAL_SINCE,
)
from sagemaker.ai_registry.data_preparer.auto_labeling.operators._rows import report_client_read
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.core.experimental import experimental
from sagemaker.core.telemetry.constants import Feature
from sagemaker.core.telemetry.telemetry_logging import _telemetry_emitter

# The labeling container's values (labeling.config.ALPHA, labeling.finalizer.MAX_CUTOFFS and
# MIN_KEPT_ROWS, labeling.folds.NEAR_COPY_COSINE, SAME_IMAGE_COSINE, NEAR_COPY_TIE, BLOCK_ROWS,
# MAX_GROUP_GOLD_SHARE and MAX_EMBED_FAILURE_SHARE).
ALPHA = 0.05
MAX_CUTOFFS = 10
MIN_KEPT_ROWS = 40
NEAR_COPY_COSINE = 0.98
SAME_IMAGE_COSINE = 0.999
NEAR_COPY_TIE = 1e-6
BLOCK_ROWS = 512
MAX_GROUP_GOLD_SHARE = 0.20
MAX_EMBED_FAILURE_SHARE = 0.02

DEFAULT_EMBEDDING_MODEL = "amazon.titan-embed-image-v1"
# The container's EMBEDDING_MODELS (region -> request id -> invoked id) and
# EMBEDDING_MODEL_SPECS (vector length, smallest side).
EMBEDDING_MODELS = {
    "us-east-1": {
        "amazon.titan-embed-image-v1": "amazon.titan-embed-image-v1",
        "amazon.nova-2-multimodal-embeddings-v1:0": "amazon.nova-2-multimodal-embeddings-v1:0",
        "cohere.embed-v4:0": "cohere.embed-v4:0",
        "twelvelabs.marengo-embed-3-0-v1:0": "twelvelabs.marengo-embed-3-0-v1:0",
    },
    "us-west-2": {
        "amazon.titan-embed-image-v1": "amazon.titan-embed-image-v1",
        "cohere.embed-v4:0": "us.cohere.embed-v4:0",
    },
}
EMBEDDING_SPECS = {
    "amazon.titan-embed-image-v1": (1024, 0),
    "amazon.nova-2-multimodal-embeddings-v1:0": (1024, 0),
    "cohere.embed-v4:0": (1536, 0),
    "twelvelabs.marengo-embed-3-0-v1:0": (512, 128),
}
PREP_LONG_SIDE = 1024
PREP_QUALITY = 95
MAX_PIXELS = 50_000_000
MAX_READ_BYTES = 64 * 1024 * 1024
IN_FLIGHT = 8
# Codes after which no embedding call can succeed: the check stops at once.
_STOP_CODES = frozenset(
    {
        "AccessDeniedException",
        "ResourceNotFoundException",
        "UnrecognizedClientException",
        "ExpiredTokenException",
        "ExpiredToken",
        "InvalidSignatureException",
        "InvalidClientTokenId",
    }
)


class GoldSizeCheck(OperatorResult):
    """What :func:`check_gold_size` found.

    ``gold_rows`` the job's gold rows; ``usable_rows`` those whose every image was read and
    embedded; ``independent_rows`` their groups (one per group); ``rows_needed`` the
    smallest kept-row count that can certify ``target`` (None without a target);
    ``enough`` whether ``independent_rows`` reaches it (None without a target);
    ``embedding_calls`` how many times the check called the embedding model: once per
    distinct file it read and prepared. A call that raised or returned no vector still
    counts, since it was made; its row is not in ``usable_rows``. ``message`` one line for
    the person.
    """

    gold_rows: int
    usable_rows: int
    independent_rows: int
    unreadable_rows: int
    largest_group_rows: int
    embedding_calls: int
    model_id: str
    region: str
    target: Optional[float] = None
    cutoffs: int = MAX_CUTOFFS
    rows_needed: Optional[int] = None
    enough: Optional[bool] = None
    message: str


def rows_needed(
    target: float, cutoffs: int = MAX_CUTOFFS, alpha: float = ALPHA, min_kept: int = MIN_KEPT_ROWS
) -> int:
    """The smallest kept-row count whose all-right lower bound clears *target*.

    The container's bound for n of n right is ``(alpha / cutoffs) ** (1 / n)`` (Clopper-Pearson,
    the alpha split over the grid); an image job also needs *min_kept* kept rows.
    """
    if not 0.0 < target < 1.0:
        raise DataPreparerOperatorError(f"target must be between 0 and 1, got {target!r}")
    alpha_adj = alpha / max(1, int(cutoffs))
    n = max(1, math.ceil(math.log(alpha_adj) / math.log(target)) - 1)
    while alpha_adj ** (1.0 / n) < target:
        n += 1
    return max(n, int(min_kept))


def near_copy_pairs(matrix, known=None) -> List[tuple]:
    """Near-copy pairs of rows, as the labeling job finds them.

    Returns pairs (a, b), a < b, of rows of *matrix* (L2-normalized vectors) at
    SAME_IMAGE_COSINE or more, and each row with its nearest other rows (ties within
    NEAR_COPY_TIE) at NEAR_COPY_COSINE or more. Two *known* rows (both with a GroupField
    value) join only at SAME_IMAGE_COSINE.
    """
    import numpy as np

    n = len(matrix)
    known = np.zeros(n, dtype=bool) if known is None else np.asarray(known, dtype=bool)
    pairs = set()
    for start in range(0, n, BLOCK_ROWS):
        sims = matrix[start : start + BLOCK_ROWS] @ matrix.T
        own = np.arange(start, min(start + BLOCK_ROWS, n))
        sims[own - start, own] = -np.inf
        same = sims >= SAME_IMAGE_COSINE
        rest = np.where(same | (known[own, None] & known[None, :]), -np.inf, sims)
        keep = same | (
            (rest >= NEAR_COPY_COSINE) & (rest >= rest.max(axis=1)[:, None] - NEAR_COPY_TIE)
        )
        pairs.update(
            (min(int(start + a), int(b)), max(int(start + a), int(b)))
            for a, b in zip(*np.nonzero(keep))
        )
    return sorted(pairs)


def row_groups(
    row_files: Sequence[Sequence[str]],
    digests: Mapping[str, str],
    vectors: Mapping[str, Any],
    group_values: Sequence[Optional[str]],
) -> List[int]:
    """Each gold row's group (its smallest row position), as the labeling job groups them.

    *row_files* holds each row's file names, *digests* maps a file name to its SHA-256,
    *vectors* maps a SHA-256 to a unit vector, and *group_values* holds each row's GroupField
    value or None.
    """
    import numpy as np

    hashes = sorted({digests[f] for files in row_files for f in files})
    parent = list(range(len(row_files) + len(hashes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    node = {h: len(row_files) + i for i, h in enumerate(hashes)}
    by_value: Dict[str, int] = {}
    named = {True: set(), False: set()}
    for i, (files, value) in enumerate(zip(row_files, group_values)):
        for f in files:
            union(i, node[digests[f]])
            named[value is not None].add(digests[f])
        if value is not None:
            union(i, by_value.setdefault(value, i))
    embedded = [h for h in hashes if h in vectors]
    if embedded:
        known = np.array([h in named[True] and h not in named[False] for h in embedded])
        matrix = np.stack([np.asarray(vectors[h], dtype=np.float64) for h in embedded])
        for a, b in near_copy_pairs(matrix, known):
            union(node[embedded[a]], node[embedded[b]])
    root: Dict[int, int] = {}
    return [root.setdefault(find(i), i) for i in range(len(row_files))]


def prepare_image(data: bytes, min_side: int = 0) -> bytes:
    """The image bytes the labeling job embeds.

    EXIF orientation applied, 8-bit RGB (16-bit and float images min-max scaled), long side
    at most 1,024 px, JPEG quality 95, padded with black to *min_side*.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DataPreparerOperatorError(
            "check_gold_size reads images with Pillow; install it (pip install pillow)"
        ) from exc
    image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "GIF", "WEBP"])
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("an image has more pixels than the job decodes")
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        import numpy as np

        values = np.asarray(image, dtype=np.float64)
        low, high = float(values.min()), float(values.max())
        values = np.round((values - low) / (high - low) * 255.0) if high > low else values * 0.0
        image = Image.fromarray(values.astype(np.uint8), "L")
    image = image.convert("RGB")
    image.thumbnail((PREP_LONG_SIDE, PREP_LONG_SIDE), Image.LANCZOS)
    if min(image.size) < min_side:
        canvas = Image.new("RGB", (max(min_side, image.width), max(min_side, image.height)))
        canvas.paste(
            image, ((canvas.width - image.width) // 2, (canvas.height - image.height) // 2)
        )
        image = canvas
    out = io.BytesIO()
    image.save(out, "JPEG", quality=PREP_QUALITY)
    return out.getvalue()


def request_body(model_id: str, jpeg: bytes) -> Dict[str, Any]:
    """The InvokeModel body of *model_id* for one prepared JPEG (the container's shapes)."""
    dimension = EMBEDDING_SPECS[model_id][0]
    b64 = base64.b64encode(jpeg).decode("ascii")
    if model_id == "amazon.titan-embed-image-v1":
        return {"inputImage": b64, "embeddingConfig": {"outputEmbeddingLength": dimension}}
    if model_id == "amazon.nova-2-multimodal-embeddings-v1:0":
        return {
            "taskType": "SINGLE_EMBEDDING",
            "singleEmbeddingParams": {
                "embeddingPurpose": "GENERIC_INDEX",
                "embeddingDimension": dimension,
                "image": {"format": "jpeg", "source": {"bytes": b64}},
            },
        }
    if model_id == "cohere.embed-v4:0":
        return {
            "input_type": "image",
            "embedding_types": ["float"],
            "images": ["data:image/jpeg;base64," + b64],
        }
    return {"inputType": "image", "image": {"mediaSource": {"base64String": b64}}}


def parse_vector(model_id: str, reply: Any):
    """The L2-normalized vector in a reply of *model_id*; None when it has none of the model's length."""
    import numpy as np

    try:
        if model_id == "amazon.titan-embed-image-v1":
            raw = reply["embedding"]
        elif model_id == "amazon.nova-2-multimodal-embeddings-v1:0":
            raw = reply["embeddings"][0]["embedding"]
        elif model_id == "cohere.embed-v4:0":
            raw = reply["embeddings"]["float"][0]
        else:
            raw = reply["data"][0]["embedding"]
        vector = np.asarray(raw, dtype=np.float64)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if vector.shape != (EMBEDDING_SPECS[model_id][0],) or not np.all(np.isfinite(vector)):
        return None
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else None


def _row_files(row: Mapping[str, Any], field: str) -> List[str]:
    value = row.get(field)
    names = value if isinstance(value, list) else [value]
    return [n for n in names if isinstance(n, str) and n.strip()]


def _error_code(error: BaseException) -> str:
    response = getattr(error, "response", None)
    return (
        str((response or {}).get("Error", {}).get("Code", "")) if isinstance(response, dict) else ""
    )


def _default_reader(prefix: str, region: str) -> Callable[[str], bytes]:
    import boto3

    if not prefix.startswith("s3://"):
        raise DataPreparerOperatorError(
            f"ImageField.S3Prefix must be an s3:// prefix, got {prefix!r}"
        )
    bucket, _, key_prefix = prefix[len("s3://") :].partition("/")
    s3 = boto3.client("s3", region_name=region)

    def read(name: str) -> bytes:
        body = s3.get_object(Bucket=bucket, Key=key_prefix + name)["Body"]
        data = body.read(MAX_READ_BYTES + 1)
        if len(data) > MAX_READ_BYTES:
            raise ValueError("an image file is larger than the check reads")
        return data

    return read


def _default_embedder(model_id: str, region: str) -> Callable[[bytes], Any]:
    import boto3
    from botocore.config import Config

    invoke_id = EMBEDDING_MODELS[region][model_id]
    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, read_timeout=120),
    )

    def embed(jpeg: bytes):
        out = client.invoke_model(
            modelId=invoke_id,
            body=json.dumps(request_body(model_id, jpeg)),
            contentType="application/json",
            accept="application/json",
        )
        return parse_vector(model_id, json.loads(out["body"].read()))

    return embed


@experimental(since=EXPERIMENTAL_SINCE, note=EXPERIMENTAL_NOTE)
@_telemetry_emitter(feature=Feature.DATA_PREPARATION, func_name="check_gold_size")
def check_gold_size(
    plan: Any,
    read_image: Optional[Callable[[str], bytes]] = None,
    embed: Optional[Callable[[bytes], Any]] = None,
    in_flight: int = IN_FLIGHT,
) -> GoldSizeCheck:
    """Count the independent gold rows of a prepared image round, before it is submitted.

    Example::

        from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import check_gold_size

        size = check_gold_size(plan)  # plan: prepare_round(..., image_field=..., eval_data=...)
        size.independent_rows, size.rows_needed, size.enough, size.message

    Args:
        plan: The :class:`RoundPlan` of ``prepare_round`` with ``image_field`` and gold rows.
        read_image: File name (relative to ``ImageField.S3Prefix``) -> bytes; default reads S3.
        embed: Prepared JPEG bytes -> L2-normalized vector or None; default calls Bedrock
            ``InvokeModel`` with the job's embedding model in the job's region.
        in_flight: Concurrent reads and embedding calls.

    Returns:
        :class:`GoldSizeCheck`. Makes one embedding call per distinct image file; no labeling
        call; reads no gold label.

    Raises:
        DataPreparerOperatorError: the plan has no image field or gold rows, the embedding
            model is not offered in the region, or the account cannot call it.
    """
    cfg = plan.document["GenerationConfig"]["DatasetOptions"]["Config"]
    image = cfg.get("ImageField") or {}
    if not image.get("Field") or not plan.gold_rows:
        raise DataPreparerOperatorError(
            "check_gold_size needs a prepared image round with gold rows (image_field and eval_data)"
        )
    if "Detection" in cfg:
        raise DataPreparerOperatorError(
            "check_gold_size sizes a class certificate; a detection job's certificate counts boxes"
        )
    embedding = cfg.get("ImageEmbedding") or {}
    model_id = embedding.get("ModelId") or DEFAULT_EMBEDDING_MODEL
    region = plan.region or ""
    if model_id not in EMBEDDING_MODELS.get(region, {}):
        raise DataPreparerOperatorError(
            f"image embedding model {model_id} is not offered in {region or 'an unset region'}; "
            f"offered: {sorted(EMBEDDING_MODELS.get(region, {})) or 'none'}"
        )
    group_field = embedding.get("GroupField")
    target = (cfg.get("Scoring") or {}).get("Target")
    read_image = read_image or _default_reader(image["S3Prefix"], region)
    embed = embed or _default_embedder(model_id, region)
    min_side = EMBEDDING_SPECS[model_id][1]

    rows = plan.gold_rows
    row_files = [_row_files(r, image["Field"]) for r in rows]
    names = sorted({f for files in row_files for f in files})
    report_client_read("check_gold_size", len(rows))

    def one(name):
        try:
            data = read_image(name)
            digest = hashlib.sha256(data).hexdigest()
            jpeg = prepare_image(data, min_side)
        except DataPreparerOperatorError:
            raise
        except Exception:  # noqa: BLE001 - an unreadable file counts against its row only
            return name, None, None
        try:
            return name, digest, embed(jpeg)
        except Exception as error:  # noqa: BLE001
            if _error_code(error) in _STOP_CODES:
                raise DataPreparerOperatorError(
                    f"the check cannot call {model_id} in {region} ({_error_code(error)}); "
                    "nothing was sent"
                ) from None
            return name, digest, None

    with ThreadPoolExecutor(max(1, int(in_flight))) as pool:
        results = list(pool.map(one, names))
    digests = {n: d for n, d, _ in results if d is not None}
    vectors: Dict[str, Any] = {}
    for n, d, v in results:
        if v is not None:
            vectors[d] = v
    embedded_names = {n for n, d, _ in results if d is not None and d in vectors}
    usable = [i for i, files in enumerate(row_files) if files and set(files) <= embedded_names]
    groups = row_groups(
        [row_files[i] for i in usable],
        digests,
        vectors,
        [
            (
                str(rows[i].get(group_field))
                if group_field and rows[i].get(group_field) is not None
                else None
            )
            for i in usable
        ],
    )
    sizes = Counter(groups)
    independent = len(sizes)
    largest = max(sizes.values()) if sizes else 0
    unreadable = len(rows) - len(usable)
    needed = rows_needed(float(target)) if target is not None else None
    enough = (independent >= needed) if needed is not None else None
    notes = [
        f"{len(usable)} of {len(rows)} gold rows usable; {independent} independent after joining "
        f"same files and near copies"
    ]
    if needed is not None:
        notes.append(
            f"a certificate at {float(target):g} needs at least {needed} kept gold rows, all right "
            f"({'enough' if enough else 'not enough'})"
        )
    else:
        notes.append("no Scoring.Target, so no certificate size to compare")
    warnings = []
    if usable and largest > MAX_GROUP_GOLD_SHARE * len(usable):
        warnings.append(
            f"one group holds {largest} of {len(usable)} usable gold rows (over "
            f"{MAX_GROUP_GOLD_SHARE:.0%}); a job with image embeddings fails on that"
        )
    if rows and unreadable > MAX_EMBED_FAILURE_SHARE * len(rows):
        warnings.append(
            f"{unreadable} of {len(rows)} gold rows have an image the check could not read or embed "
            f"(over {MAX_EMBED_FAILURE_SHARE:.0%}); the job may stop on them"
        )
    return GoldSizeCheck(
        gold_rows=len(rows),
        usable_rows=len(usable),
        independent_rows=independent,
        unreadable_rows=unreadable,
        largest_group_rows=largest,
        # A file has a digest only once it was read and prepared, and then embed() runs on it,
        # so this counts every call made, including one that raised or returned no vector.
        embedding_calls=sum(1 for _, d, _v in results if d is not None),
        model_id=model_id,
        region=region,
        target=float(target) if target is not None else None,
        rows_needed=needed,
        enough=enough,
        message="; ".join(notes),
        warnings=warnings,
    )
