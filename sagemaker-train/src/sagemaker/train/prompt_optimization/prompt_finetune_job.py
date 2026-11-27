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
"""Entry point run inside the ``from_prompt`` SageMaker Processing job.

The job bakes an optimized prompt into a fine-tuning dataset at scale. It does **not**
stage the dataset on the instance's disk: the input and output S3 URIs are passed as args
and the dataset is **streamed** S3 -> transform -> S3, so a small instance and a small EBS
volume handle any dataset size. The per-row transform is the same pure
``transform_line_stream`` the SDK uses, so there is a single source of truth.

Args:
    --input      s3:// URI of the raw dataset (a .jsonl object, or a prefix of them)
    --output     s3:// URI for the rewritten dataset (object or prefix)
    --prompt-config  local path to the JSON produced by ``prompt_finetune.prompt_config``
"""

from __future__ import absolute_import

import argparse
import codecs
import json
import logging
from urllib.parse import urlparse

_logger = logging.getLogger(__name__)
_CHUNK = 1024 * 1024


def _iter_s3_lines(s3, bucket, key):
    """Stream decoded lines from one S3 object without buffering the whole object.

    Uses an incremental UTF-8 decoder so a multi-byte character split across a chunk
    boundary is buffered rather than raising ``UnicodeDecodeError``.
    """
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    decoder = codecs.getincrementaldecoder("utf-8")()
    trailing = ""
    for chunk in body.iter_chunks(chunk_size=_CHUNK):
        text = trailing + decoder.decode(chunk)
        parts = text.split("\n")
        trailing = parts.pop()
        for part in parts:
            yield part
    trailing += decoder.decode(b"", final=True)
    if trailing:
        yield trailing


def _list_input_keys(s3, bucket, key):
    """Return the .jsonl object key(s) for an input that is a single object or a prefix."""
    if key.endswith(".jsonl"):
        return [key]
    prefix = key if key.endswith("/") else key + "/"
    keys, token = [], None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kw)
        keys.extend(o["Key"] for o in resp.get("Contents", []) if o["Key"].endswith(".jsonl"))
        token = resp.get("NextContinuationToken")
        if not token:
            break
    return keys


def _all_input_lines(s3, bucket, key):
    """Chain the lines of every input object under the given object/prefix."""
    for obj_key in _list_input_keys(s3, bucket, key):
        for line in _iter_s3_lines(s3, bucket, obj_key):
            yield line


def run(input_uri, output_uri, cfg, s3_client):
    """Stream-transform ``input_uri`` into ``output_uri`` using the prompt ``cfg``.

    Buffers the rewritten output locally to a temp file (disk, not RAM) then uploads once,
    so memory stays constant regardless of dataset size. Returns the number of rows.
    """
    import tempfile

    from sagemaker.train.prompt_optimization.prompt_finetune import transform_line_stream

    in_bucket, in_key = _split(input_uri)
    out_bucket, out_key = _split(output_uri)
    if out_key.endswith("/") or not out_key.endswith(".jsonl"):
        out_key = out_key.rstrip("/") + "/from_prompt.jsonl"

    count = 0
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
        for out_line in transform_line_stream(cfg, _all_input_lines(s3_client, in_bucket, in_key)):
            tmp.write(out_line + "\n")
            count += 1
        tmp_path = tmp.name
    s3_client.upload_file(tmp_path, out_bucket, out_key)
    _logger.info("from_prompt job: wrote %d rows to s3://%s/%s", count, out_bucket, out_key)
    return count


def _split(s3_uri):
    parsed = urlparse(s3_uri)
    return parsed.netloc, parsed.path.lstrip("/")


def main(argv=None):
    """CLI entry point for the Processing container."""
    import boto3

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-config", required=True)
    args = parser.parse_args(argv)

    with open(args.prompt_config, "r") as handle:
        cfg = json.load(handle)

    s3 = boto3.client("s3")
    run(args.input, args.output, cfg, s3)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
