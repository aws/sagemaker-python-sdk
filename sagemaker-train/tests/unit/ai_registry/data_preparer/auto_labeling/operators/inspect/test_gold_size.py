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
"""check_gold_size: independent gold rows of an image round before it is sent (no labeler)."""

from __future__ import absolute_import

import io
import json

import pytest

from sagemaker.ai_registry.data_preparer.exceptions import DataPreparerOperatorError
from sagemaker.ai_registry.data_preparer.auto_labeling.operators import check_gold_size
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.inspect import gold_size as G
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import round as R

np = pytest.importorskip("numpy")

SPEC = "# Spec\nLabel `a` or `b` from the picture.\n## Label Set\n- a\n- b\n"
JURY = "us.anthropic.claude-haiku-5-5,us.anthropic.claude-sonnet-4-6"


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _random_units(n, dim=64, seed=0):
    rng = np.random.default_rng(seed)
    return [_unit(rng.normal(size=dim)) for _ in range(n)]


def _near(v, cosine, seed=1):
    """A unit vector at *cosine* to unit vector *v*."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=len(v))
    w = _unit(w - (w @ v) * v)
    return _unit(cosine * v + np.sqrt(1 - cosine**2) * w)


# --- the certificate size ---------------------------------------------------------------


class TestRowsNeeded:
    @pytest.mark.parametrize("target,expected", [(0.90, 51), (0.95, 104), (0.97, 174)])
    def test_ten_cutoffs(self, target, expected):
        assert G.rows_needed(target) == expected

    @pytest.mark.parametrize("target", [0.85, 0.9, 0.93, 0.95, 0.97, 0.99])
    def test_smallest_count_whose_all_right_bound_clears(self, target):
        n = G.rows_needed(target, min_kept=1)
        alpha = G.ALPHA / G.MAX_CUTOFFS
        assert alpha ** (1 / n) >= target > alpha ** (1 / (n - 1))

    def test_image_minimum_of_forty_kept_rows(self):
        # One cutoff at 0.90 needs 29 rows all right (the spot-check size); an image job needs 40.
        assert G.rows_needed(0.90, cutoffs=1, min_kept=1) == 29
        assert G.rows_needed(0.90, cutoffs=1) == 40

    @pytest.mark.parametrize("target", [0, 1, 1.5, -0.1])
    def test_target_outside_zero_one_is_refused(self, target):
        with pytest.raises(DataPreparerOperatorError):
            G.rows_needed(target)


# --- the container's grouping rule ------------------------------------------------------


class TestNearCopyPairs:
    def test_nearest_pair_at_098_joins_and_097_does_not(self):
        base = _random_units(4)
        m = np.stack(base + [_near(base[0], 0.985), _near(base[1], 0.97)])
        assert G.near_copy_pairs(m) == [(0, 4)]

    def test_two_known_rows_join_only_as_the_same_picture(self):
        a = _random_units(1)[0]
        m = np.stack([a, _near(a, 0.985)])
        assert G.near_copy_pairs(m, known=[True, True]) == []
        assert G.near_copy_pairs(np.stack([a, _near(a, 0.9995)]), known=[True, True]) == [(0, 1)]

    def test_groups_join_same_bytes_group_values_and_near_copies(self):
        vec = _random_units(5)
        vec.append(_near(vec[4], 0.99))
        files = [["f0"], ["f1"], ["f2"], ["f3"], ["f4"], ["f5"]]
        digests = {"f0": "h0", "f1": "h0", "f2": "h2", "f3": "h3", "f4": "h4", "f5": "h5"}
        vectors = {"h0": vec[0], "h2": vec[2], "h3": vec[3], "h4": vec[4], "h5": vec[5]}
        groups = G.row_groups(files, digests, vectors, [None, None, "p1", "p1", None, None])
        assert groups == [0, 0, 2, 2, 4, 4]


# --- check_gold_size on a prepared round --------------------------------------------------


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _plan(tmp_path, n, target=0.9, subject=lambda i: f"p{i}", **extra):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC)
    rows = [
        {"id": f"d{i}", "image": f"i{i}.png", "patient_id": subject(i), "gt_label": "ab"[i % 2]}
        for i in range(n)
    ]
    data = _write(tmp_path / "gold.jsonl", rows)
    return R.prepare_round(
        spec=str(spec),
        input_data=data,
        out=str(tmp_path / "work" / "labeled_dataset.json"),
        project_dir=str(tmp_path),
        stage="corpus",
        generation_model_id="us.anthropic.claude-sonnet-4-6",
        task="classification",
        text_fields="",
        eval_data=data,
        jury_models=JURY,
        review_dataset_name="images-review",
        target=target,
        s3_prefix="s3://b/p/",
        region="us-west-2",
        role_arn="arn:aws:iam::123456789012:role/r",
        run_id="run-1",
        image_field="image",
        image_s3_prefix="s3://bkt/images/",
        **extra,
    )


class _Images:
    """Fake S3 and a fake embedding model: file name -> PNG bytes, prepared JPEG -> vector."""

    def __init__(self, vectors, same_bytes=None, unreadable=()):
        image_mod = pytest.importorskip("PIL.Image")
        self.png, self.vec, self.calls = {}, {}, []
        self.unreadable = set(unreadable)
        same_bytes = same_bytes or {}
        for k, name in enumerate(sorted(vectors)):
            out = io.BytesIO()
            image_mod.new("RGB", (8, 8), (k % 256, (7 * k) % 256, k // 256)).save(out, "PNG")
            self.png[name] = out.getvalue()
        for name, twin in same_bytes.items():
            self.png[name] = self.png[twin]
        for name, v in vectors.items():
            self.vec[G.prepare_image(self.png[name])] = v

    def read(self, name):
        if name in self.unreadable:
            raise OSError("not found")
        return self.png[name]

    def embed(self, jpeg):
        self.calls.append(jpeg)
        return self.vec[jpeg]


def _distinct(n, copies=0, cosine=0.99):
    """n vectors for i0..i{n-1}; the last *copies* are near copies of the first *copies*."""
    vec = _random_units(n, seed=7)
    for k in range(copies):
        vec[n - copies + k] = _near(vec[k], cosine, seed=100 + k)
    return {f"i{i}.png": v for i, v in enumerate(vec)}


class TestCheckGoldSize:
    def test_enough_independent_rows(self, tmp_path):
        images = _Images(_distinct(60, copies=5))
        out = check_gold_size(_plan(tmp_path, 60), read_image=images.read, embed=images.embed)
        assert (out.gold_rows, out.usable_rows, out.independent_rows) == (60, 60, 55)
        assert (out.target, out.rows_needed, out.enough) == (0.9, 51, True)
        assert out.embedding_calls == 60 and out.model_id == G.DEFAULT_EMBEDDING_MODEL

    def test_near_copies_make_it_not_enough(self, tmp_path):
        # 60 rows, 10 of them near copies: 50 independent rows, under the 51 a 0.90 certificate needs.
        images = _Images(_distinct(60, copies=10))
        out = check_gold_size(_plan(tmp_path, 60), read_image=images.read, embed=images.embed)
        assert (out.independent_rows, out.rows_needed, out.enough) == (50, 51, False)
        assert "not enough" in out.message

    def test_looser_copies_stay_independent(self, tmp_path):
        images = _Images(_distinct(60, copies=10, cosine=0.95))
        out = check_gold_size(_plan(tmp_path, 60), read_image=images.read, embed=images.embed)
        assert out.independent_rows == 60 and out.enough is True

    def test_same_bytes_are_one_row(self, tmp_path):
        vectors = _distinct(6)
        images = _Images(vectors, same_bytes={"i5.png": "i4.png"})
        images.vec[G.prepare_image(images.png["i4.png"])] = vectors["i4.png"]
        out = check_gold_size(_plan(tmp_path, 6), read_image=images.read, embed=images.embed)
        assert out.independent_rows == 5 and out.largest_group_rows == 2

    def test_group_field_joins_rows_of_one_subject(self, tmp_path):
        plan = _plan(
            tmp_path,
            6,
            subject=lambda i: f"p{i // 3}",
            trained_vote="cascade",
            group_field="patient_id",
        )
        images = _Images(_distinct(6))
        out = check_gold_size(plan, read_image=images.read, embed=images.embed)
        assert out.independent_rows == 2
        assert out.warnings and "one group holds 3 of 6" in out.warnings[0]

    def test_labels_are_never_read(self, tmp_path):
        plan = _plan(tmp_path, 60)
        images = _Images(_distinct(60, copies=5))
        before = check_gold_size(plan, read_image=images.read, embed=images.embed).to_json()
        for g in plan.gold_rows:
            g["gt_label"] = "b" if g["gt_label"] == "a" else "a"
        after = check_gold_size(plan, read_image=images.read, embed=images.embed).to_json()
        assert before == after

    def test_unreadable_images_count_against_their_rows(self, tmp_path):
        images = _Images(_distinct(60), unreadable={"i0.png", "i1.png"})
        out = check_gold_size(_plan(tmp_path, 60), read_image=images.read, embed=images.embed)
        assert (out.usable_rows, out.unreadable_rows, out.independent_rows) == (58, 2, 58)
        assert out.embedding_calls == 58
        assert any("could not read or embed" in w for w in out.warnings)

    def test_failed_embedding_counts_against_its_row(self, tmp_path):
        images = _Images(_distinct(6))
        first = G.prepare_image(images.png["i0.png"])
        images.vec[first] = None
        out = check_gold_size(_plan(tmp_path, 6), read_image=images.read, embed=images.embed)
        assert (out.usable_rows, out.unreadable_rows) == (5, 1)
        # The call that returned no vector was still made.
        assert out.embedding_calls == 6

    def test_an_embedding_call_that_raises_is_counted_as_a_call(self, tmp_path):
        # A non-stop error from embed() leaves its row out of usable_rows; the call was still
        # made, so embedding_calls counts it, as the GoldSizeCheck docstring says.
        images = _Images(_distinct(6))
        bad = G.prepare_image(images.png["i0.png"])

        def embed(jpeg):
            images.calls.append(jpeg)
            if jpeg == bad:
                raise RuntimeError("model error")
            return images.vec[jpeg]

        out = check_gold_size(_plan(tmp_path, 6), read_image=images.read, embed=embed)
        assert (out.usable_rows, out.unreadable_rows, out.independent_rows) == (5, 1, 5)
        assert out.embedding_calls == len(images.calls) == 6

    def test_no_access_stops_the_check(self, tmp_path):
        images = _Images(_distinct(6))

        class Denied(Exception):
            response = {"Error": {"Code": "AccessDeniedException"}}

        def embed(_):
            raise Denied()

        with pytest.raises(DataPreparerOperatorError, match="nothing was sent"):
            check_gold_size(_plan(tmp_path, 6), read_image=images.read, embed=embed)

    def test_without_a_target_no_size_is_compared(self, tmp_path):
        plan = _plan(tmp_path, 6, target=None)
        images = _Images(_distinct(6))
        out = check_gold_size(plan, read_image=images.read, embed=images.embed)
        assert out.rows_needed is None and out.enough is None

    def test_text_round_is_refused(self, tmp_path):
        spec = tmp_path / "spec.md"
        spec.write_text(SPEC)
        data = _write(
            tmp_path / "t.jsonl", [{"id": f"t{i}", "text": "x", "gt_label": "a"} for i in range(4)]
        )
        plan = R.prepare_round(
            spec=str(spec),
            input_data=data,
            out=str(tmp_path / "w" / "o.jsonl"),
            project_dir=str(tmp_path),
            stage="dev",
            generation_model_id="us.anthropic.claude-sonnet-4-6",
            task="classification",
            eval_data=data,
            s3_prefix="s3://b/p/",
            region="us-west-2",
            role_arn="arn:aws:iam::123456789012:role/r",
            run_id="run-2",
        )
        with pytest.raises(DataPreparerOperatorError, match="image round"):
            check_gold_size(plan, read_image=lambda n: b"", embed=lambda j: None)

    def test_model_not_offered_in_the_region_is_refused(self, tmp_path):
        plan = _plan(
            tmp_path,
            6,
            trained_vote="cascade",
            image_embedding_model="twelvelabs.marengo-embed-3-0-v1:0",
        )
        with pytest.raises(DataPreparerOperatorError, match="not offered"):
            check_gold_size(plan, read_image=lambda n: b"", embed=lambda j: None)


class TestPrepareImage:
    def test_long_side_capped_and_jpeg(self):
        image_mod = pytest.importorskip("PIL.Image")
        out = io.BytesIO()
        image_mod.new("RGBA", (2048, 512), (10, 20, 30, 128)).save(out, "PNG")
        jpeg = G.prepare_image(out.getvalue())
        img = image_mod.open(io.BytesIO(jpeg))
        assert img.format == "JPEG" and img.size == (1024, 256) and img.mode == "RGB"

    def test_small_image_padded_to_the_model_minimum(self):
        image_mod = pytest.importorskip("PIL.Image")
        out = io.BytesIO()
        image_mod.new("L", (64, 32), 200).save(out, "PNG")
        img = image_mod.open(io.BytesIO(G.prepare_image(out.getvalue(), min_side=128)))
        assert img.size == (128, 128)

    def test_request_and_reply_shapes(self):
        body = G.request_body("amazon.titan-embed-image-v1", b"\xff")
        assert body["embeddingConfig"] == {"outputEmbeddingLength": 1024}
        v = G.parse_vector("amazon.titan-embed-image-v1", {"embedding": [3.0, 4.0] + [0.0] * 1022})
        assert v[:2].tolist() == [0.6, 0.8]
        assert G.parse_vector("amazon.titan-embed-image-v1", {"embedding": [1.0]}) is None
