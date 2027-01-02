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
"""Tests for reading CloudWatch log events for SageMaker jobs."""

from __future__ import absolute_import

from unittest.mock import Mock, call

from sagemaker.core.logs import log_stream


def test_log_stream_follows_empty_page_until_token_stops_advancing():
    client = Mock()
    event = {"timestamp": 10, "message": "training complete"}
    client.get_log_events.side_effect = [
        {"nextForwardToken": "a", "events": []},
        {"nextForwardToken": "b", "events": [event]},
        {"nextForwardToken": "b", "events": []},
    ]

    assert list(log_stream(client, "group", "stream", start_time=10)) == [event]
    args = dict(logGroupName="group", logStreamName="stream", startTime=10, startFromHead=True)
    assert client.get_log_events.call_args_list == [
        call(**args),
        call(nextToken="a", **args),
        call(nextToken="b", **args),
    ]


def test_log_stream_preserves_remaining_skip_across_empty_page():
    client = Mock()
    events = [{"timestamp": 10, "message": str(i)} for i in range(3)]
    client.get_log_events.side_effect = [
        {"nextForwardToken": "a", "events": events[:1]},
        {"nextForwardToken": "b", "events": []},
        {"nextForwardToken": "c", "events": events[1:]},
        {"nextForwardToken": "c", "events": []},
    ]

    assert list(log_stream(client, "group", "stream", start_time=10, skip=2)) == events[2:]
