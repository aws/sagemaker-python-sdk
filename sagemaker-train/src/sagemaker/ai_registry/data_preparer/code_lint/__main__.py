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
"""Command line of :func:`~sagemaker.ai_registry.data_preparer.code_lint.lint_job_code`.

    python -m sagemaker.ai_registry.data_preparer.code_lint --kind sdg generation.py [verifiers.py]
    python -m sagemaker.ai_registry.data_preparer.code_lint --kind byoc transformer.py
    python -m sagemaker.ai_registry.data_preparer.code_lint --list-modules {sdg,byoc}

Prints the report (``CodeLintResult.to_json()``) as JSON on stdout and exits 0
with no error (warnings allowed), 1 with at least one error, 2 on a usage error or
a path it cannot read, with the reason on stderr and nothing on stdout.
``--list-modules`` prints :func:`module_lists` for the kind and exits 0.
"""

from __future__ import absolute_import

import argparse
import json
import sys

from sagemaker.ai_registry.data_preparer.code_lint import lint as _lint
from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError

_PROG = "python -m sagemaker.ai_registry.data_preparer.code_lint"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description=_lint.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--kind",
        choices=_lint.KINDS,
        help="sdg: the PATHs are one SDG job's code artifacts; "
        "byoc: each PATH is one custom code module",
    )
    parser.add_argument(
        "--list-modules",
        choices=_lint.KINDS,
        metavar="{sdg,byoc}",
        help="print the module lists of a kind as JSON instead of checking code",
    )
    parser.add_argument("paths", nargs="*", metavar="PATH")
    return parser


def main(argv=None) -> int:
    """Run the command line on ``argv`` (default ``sys.argv[1:]``); return the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.list_modules:
        if args.kind or args.paths:
            parser.error("--list-modules takes no --kind and no PATH")
    elif not args.kind:
        parser.error("the following arguments are required: --kind")
    elif not args.paths:
        parser.error("the following arguments are required: PATH")
    try:
        if args.list_modules:
            print(json.dumps(_lint.module_lists(args.list_modules), indent=2))
            return 0
        result = _lint.lint_job_code(args.paths, args.kind)
    except DataPreparerOperatorError as exc:
        print(f"code_lint: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_json(), indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
