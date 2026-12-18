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

"""Unit tests for sagemaker.core.local.data batch strategies"""

from __future__ import absolute_import

import sys
import time

import pytest

from sagemaker.core.local.data import MultiRecordStrategy


class _ListSplitter:
    """A minimal Splitter stand-in that yields pre-set records."""

    def __init__(self, records):
        self._records = records

    def split(self, file):  # pylint: disable=unused-argument
        for record in self._records:
            yield record


def test_multi_record_strategy_pad_bytes():
    """Binary records must not raise TypeError from str + bytes concatenation."""
    records = [b"abc", b"def", b"ghi"]
    strategy = MultiRecordStrategy(_ListSplitter(records))

    result = list(strategy.pad("dummy", size=6))

    assert result == [b"abcdefghi"]
    assert all(isinstance(chunk, bytes) for chunk in result)


def test_multi_record_strategy_pad_str():
    """Text records continue to be grouped as strings."""
    records = ["abc", "def", "ghi"]
    strategy = MultiRecordStrategy(_ListSplitter(records))

    result = list(strategy.pad("dummy", size=6))

    assert result == ["abcdefghi"]
    assert all(isinstance(chunk, str) for chunk in result)


def test_multi_record_strategy_pad_empty():
    """An empty split yields nothing instead of raising."""
    strategy = MultiRecordStrategy(_ListSplitter([]))

    result = list(strategy.pad("dummy", size=6))

    assert result == []


def _greedy_batches(records, size):
    """Fill each batch with records while sys.getsizeof() of it stays under the limit."""
    size_in_bytes = size * 1024 * 1024
    batches = []
    batch = b"" if isinstance(records[0], bytes) else ""
    for record in records:
        if sys.getsizeof(batch + record) < size_in_bytes:
            batch += record
        else:
            batches.append(batch)
            batch = record
    batches.append(batch)
    return batches


@pytest.mark.parametrize(
    "records",
    [
        ["%04d,abc\n" % i for i in range(300)],
        ["r%d,%s\n" % (i, "x" * (i % 37)) for i in range(300)],
        ["caf\xe9 %d\n" % i if i % 50 == 7 else "row %d\n" % i for i in range(300)],
        ["\u20ac%d\n" % i if i % 60 == 11 else "row %d\n" % i for i in range(300)],
        ["\U0001f600%d\n" % i if i % 70 == 13 else "row %d\n" % i for i in range(300)],
        ["", "a\n", "", "", "\xe9\n", ""] * 400,
        [b"%04d,abc\n" % i for i in range(300)],
        [b"r%d,%s\n" % (i, b"x" * (i % 37)) for i in range(300)],
    ],
)
def test_multi_record_strategy_pad_fills_each_batch_up_to_the_limit(records):
    """Records are grouped greedily, by the size of the joined batch."""
    size = 400 / (1024 * 1024)
    strategy = MultiRecordStrategy(_ListSplitter(records))

    batches = list(strategy.pad("dummy", size=size))

    assert len(batches) > 1
    assert batches == _greedy_batches(records, size)


@pytest.mark.parametrize(
    "records",
    [
        ["\xe9", "", "b"],
        ["abc" * 10, "\xe9", "", "b"],
        ["abc", "\xe9", "", "b"],
        ["abc" * 10, "\xe9", "b", "", "c"],
    ],
)
def test_multi_record_strategy_pad_one_character_records(records):
    """A one-character record can be a shared str whose size includes a UTF-8 copy."""
    size = sys.getsizeof("\xe9") / (1024 * 1024)
    strategy = MultiRecordStrategy(_ListSplitter(records))

    assert list(strategy.pad("dummy", size=size)) == _greedy_batches(records, size)


def test_multi_record_strategy_pad_unlimited_size():
    """size=0 puts every record in one batch."""
    records = ["row %d\n" % i for i in range(1000)]
    strategy = MultiRecordStrategy(_ListSplitter(records))

    assert list(strategy.pad("dummy", size=0)) == ["".join(records)]


def test_multi_record_strategy_pad_mixed_record_types():
    """Mixing str and bytes records still raises TypeError."""
    strategy = MultiRecordStrategy(_ListSplitter(["abc", b"def"]))

    with pytest.raises(TypeError, match="can only concatenate str"):
        list(strategy.pad("dummy", size=6))


def test_multi_record_strategy_pad_many_small_records_is_linear():
    """Filling a large batch does not copy the batch again for each record."""
    records = ["%095d\n" % i for i in range(64 * 1024)]  # 6 MB of 96-byte lines
    strategy = MultiRecordStrategy(_ListSplitter(records))

    start = time.perf_counter()
    batches = list(strategy.pad("dummy", size=6))
    elapsed = time.perf_counter() - start

    assert "".join(batches) == "".join(records)
    assert elapsed < 2
