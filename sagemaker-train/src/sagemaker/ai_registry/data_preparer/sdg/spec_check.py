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
"""Command line of :func:`~sagemaker.ai_registry.data_preparer.sdg.check_spec`.

    python -m sagemaker.ai_registry.data_preparer.sdg.spec_check SPEC.md
    python -m sagemaker.ai_registry.data_preparer.sdg.spec_check SPEC.md --has-input-data
    python -m sagemaker.ai_registry.data_preparer.sdg.spec_check SPEC.md --no-input-data

Prints the result (``SpecCheckResult.to_json()``) as JSON on stdout and exits 0
with no error (warnings allowed), 1 with at least one error, 2 on a usage error or
a spec it cannot read, with the reason on stderr and nothing on stdout. Pass
``--has-input-data`` when the job gets ``InputDataS3Uri`` and ``--no-input-data``
when it does not, so the Input Data section is checked; without either it is not.
"""

from __future__ import absolute_import

import argparse
import json
import sys

from sagemaker.ai_registry.data_preparer.sdg import spec as _spec

_PROG = "python -m sagemaker.ai_registry.data_preparer.sdg.spec_check"


def main(argv=None) -> int:
    """Run the command line on ``argv`` (default ``sys.argv[1:]``); return the exit code."""
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description=_spec.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("spec", metavar="SPEC", help="the spec file (.md or .txt)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--has-input-data",
        dest="has_input_data",
        action="store_const",
        const=True,
        help="the job is given input data: the Input Data section is required",
    )
    group.add_argument(
        "--no-input-data",
        dest="has_input_data",
        action="store_const",
        const=False,
        help="the job has no input data: the Input Data section must be omitted",
    )
    args = parser.parse_args(argv)
    try:
        with open(args.spec, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        reason = getattr(exc, "strerror", None) or exc
        print(f"spec_check: cannot read {args.spec}: {reason}", file=sys.stderr)
        return 2
    result = _spec.check_spec(text, has_input_data=args.has_input_data)
    print(json.dumps(result.to_json(), indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
