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
"""Tests for the from_prompt Processing-job entry point (streams S3 -> transform -> S3)."""

import json

from sagemaker.train.prompt_optimization import prompt_finetune_job as job
from sagemaker.train.prompt_optimization.prompt_finetune import OSS, prompt_config
from sagemaker.train.prompt_optimization.prompt_template import PromptTemplate


class _FakeBody:
    def __init__(self, data: bytes):
        self._data = data

    def iter_chunks(self, chunk_size=1024):
        for i in range(0, len(self._data), chunk_size):
            yield self._data[i : i + chunk_size]


class _FakeS3:
    """Minimal in-memory S3 double: get_object, list_objects_v2, upload_file."""

    def __init__(self, objects):
        self.objects = dict(objects)  # {(bucket, key): bytes}
        self.uploaded = {}  # {(bucket, key): local_path}

    def get_object(self, Bucket, Key):
        return {"Body": _FakeBody(self.objects[(Bucket, Key)])}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        contents = [{"Key": k} for (b, k) in self.objects if b == Bucket and k.startswith(Prefix)]
        return {"Contents": contents}

    def upload_file(self, local_path, bucket, key):
        with open(local_path, "r") as handle:
            self.uploaded[(bucket, key)] = handle.read()


_PROMPT = PromptTemplate("Classify: {{review}}", system="You are a classifier.")


def test_run_streams_single_object_and_writes_output(tmp_path):
    rows = [
        {"query": "loved it", "response": "positive"},
        {"query": "hated it", "response": "negative"},
    ]
    data = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    s3 = _FakeS3({("in-bucket", "data/train.jsonl"): data})

    n = job.run(
        "s3://in-bucket/data/train.jsonl",
        "s3://out-bucket/out/",
        prompt_config(_PROMPT, OSS),
        s3,
    )
    assert n == 2
    # Output written to the normalised object key under the prefix.
    written = s3.uploaded[("out-bucket", "out/from_prompt.jsonl")]
    out_rows = [json.loads(line) for line in written.splitlines()]
    assert out_rows[0]["messages"][0] == {"role": "system", "content": "You are a classifier."}
    assert out_rows[0]["messages"][1]["content"] == "Classify: loved it"
    assert out_rows[1]["messages"][2]["content"] == "negative"


def test_iter_s3_lines_handles_multibyte_char_split_across_chunks():
    # A 4-byte emoji whose bytes straddle a 1-byte-chunk boundary must not raise.
    line = json.dumps({"query": "nice 😀 day", "response": "positive"}, ensure_ascii=False)
    data = (line + "\n").encode("utf-8")
    s3 = _FakeS3({("b", "k.jsonl"): data})
    # Force the smallest possible chunking so the emoji's bytes span boundaries.
    original = job._CHUNK
    job._CHUNK = 1
    try:
        lines = list(job._iter_s3_lines(s3, "b", "k.jsonl"))
    finally:
        job._CHUNK = original
    assert lines == [line]
    assert json.loads(lines[0])["query"] == "nice 😀 day"
    d1 = (json.dumps({"query": "a", "response": "x"}) + "\n").encode()
    d2 = (json.dumps({"query": "b", "response": "y"}) + "\n").encode()
    s3 = _FakeS3(
        {
            ("b", "p/part-0.jsonl"): d1,
            ("b", "p/part-1.jsonl"): d2,
            ("b", "p/_SUCCESS"): b"",  # non-jsonl ignored
        }
    )
    n = job.run("s3://b/p/", "s3://b/out/res.jsonl", prompt_config(_PROMPT, OSS), s3)
    assert n == 2
    assert ("b", "out/res.jsonl") in s3.uploaded
