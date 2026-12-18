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
"""Rebuild ``inference_profiles.json`` from the live ``ListInferenceProfiles`` API.

Not run in CI: it needs AWS credentials allowed to call ``bedrock:ListInferenceProfiles`` in every
region below. It reads only. Usage::

    python refresh_inference_profiles.py [--profile NAME] [--write] [--as-of YYYY-MM-DD]

Without ``--write`` it prints how the live API differs from the saved file and exits 1 on any
difference. With ``--write`` it saves the new file. Then copy the change into
``operators/_profiles.py`` (tables and ``TABLES_AS_OF``) and run ``test_profiles.py``, which fails
until the two agree.

The set of models is the one the saved file already names (``--models`` adds or replaces). The
script never adds a model on its own; it lists regional profiles it saw for other models so a
person can decide. Regions are the US regions and the mapped regions of the saved file, plus
``--extra-regions`` (read and reported only, never mapped).
"""

from __future__ import absolute_import, print_function

import argparse
import datetime
import json
import sys
from pathlib import Path

FIXTURE = Path(__file__).with_name("inference_profiles.json")
DEFAULT_EXTRA_REGIONS = ("ca-central-1", "ap-northeast-2", "ap-southeast-1")
COMMENT = (
    "Bedrock inference profiles per source region, from aws bedrock list-inference-profiles in "
    "each region named, on the as_of date. Mirrors operators._profiles; a change to one needs the "
    "same change to the other. Rebuild with refresh_inference_profiles.py."
)


def list_profile_ids(session, region):
    """Every system-defined inference-profile id *region* lists."""
    client = session.client("bedrock", region_name=region)
    ids = set()
    kwargs = {"typeEquals": "SYSTEM_DEFINED", "maxResults": 1000}
    while True:
        page = client.list_inference_profiles(**kwargs)
        ids.update(p["inferenceProfileId"] for p in page.get("inferenceProfileSummaries", []))
        token = page.get("nextToken")
        if not token:
            return ids
        kwargs["nextToken"] = token


def build(ids_by_region, us_regions, region_geography, models, as_of):
    """The fixture dict from the live profile ids."""
    source = {}
    for model in sorted(models):
        per_geo = {}
        for region, geo in region_geography.items():
            if "%s.%s" % (geo, model) in ids_by_region[region]:
                per_geo.setdefault(geo, []).append(region)
        source[model] = {g: sorted(r) for g, r in sorted(per_geo.items())}
    return {
        "_comment": COMMENT,
        "as_of": as_of,
        "us_regions": sorted(us_regions),
        "region_profile_geography": dict(sorted(region_geography.items())),
        "source_regions": source,
    }


def notes(ids_by_region, us_regions, region_geography, models, extra_regions):
    """Findings a person must judge: missing us. profiles, unlisted models, extra regions."""
    out = []
    for region in sorted(us_regions):
        for model in sorted(models):
            if "us.%s" % model not in ids_by_region[region]:
                out.append("US region %s lists no us.%s" % (region, model))
    for region, geo in sorted(region_geography.items()):
        other = sorted(
            i[len(geo) + 1 :]
            for i in ids_by_region[region]
            if i.startswith(geo + ".") and i[len(geo) + 1 :] not in models
        )
        if other:
            out.append(
                "%s lists %s. profiles for models not in the tables: %s"
                % (region, geo, ", ".join(other))
            )
    for region in sorted(extra_regions):
        hits = sorted(
            i
            for i in ids_by_region[region]
            if i.split(".", 1)[-1] in models and not i.startswith("global.")
        )
        out.append("unmapped %s lists for table models: %s" % (region, ", ".join(hits) or "none"))
    return out


def diff(old, new):
    """Line per difference between two fixture dicts (the comment and date are ignored)."""
    out = []
    for key in ("us_regions", "region_profile_geography"):
        if old.get(key) != new.get(key):
            out.append("%s: saved %s, live %s" % (key, old.get(key), new.get(key)))
    old_s, new_s = old.get("source_regions", {}), new.get("source_regions", {})
    for model in sorted(set(old_s) | set(new_s)):
        o, n = old_s.get(model, {}), new_s.get(model, {})
        for geo in sorted(set(o) | set(n)):
            if o.get(geo, []) != n.get(geo, []):
                out.append(
                    "%s %s: saved %s, live %s" % (model, geo, o.get(geo, []), n.get(geo, []))
                )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", help="AWS profile name")
    parser.add_argument("--write", action="store_true", help="save the live result to the fixture")
    parser.add_argument("--as-of", default=datetime.date.today().isoformat())
    parser.add_argument("--models", nargs="*", help="models (id after us.) to add")
    parser.add_argument("--only-models", action="store_true", help="--models is the whole set")
    parser.add_argument("--extra-regions", nargs="*", default=list(DEFAULT_EXTRA_REGIONS))
    args = parser.parse_args(argv)

    import boto3  # imported here so the module loads without boto3

    saved = json.loads(FIXTURE.read_text())
    models = set() if args.only_models else set(saved["source_regions"])
    models.update(args.models or [])
    us_regions = list(saved["us_regions"])
    region_geography = dict(saved["region_profile_geography"])
    extra = [r for r in args.extra_regions if r not in region_geography and r not in us_regions]

    session = boto3.Session(profile_name=args.profile)
    regions = sorted(set(us_regions) | set(region_geography) | set(extra))
    ids_by_region = {r: list_profile_ids(session, r) for r in regions}
    live = build(ids_by_region, us_regions, region_geography, models, args.as_of)
    for line in notes(ids_by_region, us_regions, region_geography, models, extra):
        print("note: " + line)
    changes = diff(saved, live)
    for line in changes:
        print("diff: " + line)
    if args.write:
        FIXTURE.write_text(json.dumps(live, indent=2, sort_keys=True) + "\n")
        print("wrote %s (as_of %s)" % (FIXTURE, args.as_of))
        return 0
    print("%d differences from the saved file" % len(changes))
    return 1 if changes else 0


if __name__ == "__main__":
    sys.exit(main())
