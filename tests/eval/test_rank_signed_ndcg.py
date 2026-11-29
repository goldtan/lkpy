# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

import math

import numpy as np

import hypothesis.strategies as st
from hypothesis import given
from pytest import approx, mark, raises, warns

from lenskit.data import ItemList
from lenskit.diagnostics import DataWarning
from lenskit.metrics import NDCG, MeasurementCollector, SignedNDCG
from lenskit.metrics.ranking import LogRankWeight
from lenskit.testing import integer_ids

PAPER_WEIGHT = LogRankWeight(offset=1)


def reference_sndcg_at_k(topk_items, pos_items, neg_items, k=20, gamma=1.0):
    """
    Reference implementation of Signed NDCG@K from the authors' benchmark code
    for *Sign-aware Recommendation Needs Sign-aware Evaluation*
    (arXiv:2609.33346), ``sndcg_at_k`` in ``eval/metrics.py``.
    """
    sdcg = 0.0
    for i, item in enumerate(topk_items[:k]):
        discount = 1.0 / np.log2(i + 2)
        if item in pos_items:
            sdcg += 1.0 * discount
        elif item in neg_items:
            sdcg -= gamma * discount
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(pos_items), k)))
    return sdcg / idcg if idcg > 0 else 0.0


def example_lists():
    """
    Five recommended items: 1 and 3 are positive, 2 and 4 are negative, 5 is
    unobserved; item 6 is a positive that was not recommended.
    """
    recs = ItemList([1, 2, 3, 4, 5], ordered=True)
    truth = ItemList([1, 2, 3, 4, 6], rating=[5.0, 1.0, 4.0, 3.0, 5.0])
    return recs, truth


def test_sndcg_hand_example():
    recs, truth = example_lists()
    val = SignedNDCG(threshold=4).measure_list(recs, truth)
    assert val == approx((1 / math.log2(3) - 0.5) / (2 + 1 / math.log2(3)))
    assert val == approx(0.04977, abs=1e-5)


def test_sndcg_hand_example_paper_weight():
    recs, truth = example_lists()
    val = SignedNDCG(threshold=4, weight=PAPER_WEIGHT).measure_list(recs, truth)
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert val == approx((1 - 1 / math.log2(3) + 0.5 - 1 / math.log2(5)) / ideal)
    assert val == approx(0.20573, abs=1e-5)


def test_sndcg_hand_example_gamma():
    recs, truth = example_lists()
    val = SignedNDCG(threshold=4, gamma=0.5, weight=PAPER_WEIGHT).measure_list(recs, truth)
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert val == approx((1.5 - 0.5 / math.log2(3) - 0.5 / math.log2(5)) / ideal)


def test_sndcg_hand_example_truncated():
    recs, truth = example_lists()
    val = SignedNDCG(2, threshold=4, weight=PAPER_WEIGHT).measure_list(recs, truth)
    assert val == approx((1 - 1 / math.log2(3)) / (1 + 1 / math.log2(3)))


def test_sndcg_perfect():
    recs = ItemList([1, 6, 3, 5], ordered=True)
    _recs, truth = example_lists()
    assert SignedNDCG(threshold=4).measure_list(recs, truth) == approx(1.0)


def test_sndcg_all_negative_top():
    recs = ItemList([2, 4], ordered=True)
    _recs, truth = example_lists()
    val = SignedNDCG(threshold=4, weight=PAPER_WEIGHT).measure_list(recs, truth)
    assert val == approx(-(1 + 1 / math.log2(3)) / (1 + 1 / math.log2(3) + 0.5))


def test_sndcg_label():
    assert SignedNDCG(threshold=4).label == "SignedNDCG"
    assert SignedNDCG(10, threshold=4).label == "SignedNDCG@10"


def test_sndcg_k_deprecated():
    with warns(DeprecationWarning):
        metric = SignedNDCG(k=5, threshold=4)
    assert metric.n == 5


def test_sndcg_neg_threshold_middle_band():
    recs, truth = example_lists()
    val = SignedNDCG(threshold=4, neg_threshold=3, weight=PAPER_WEIGHT).measure_list(recs, truth)
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert val == approx((1 - 1 / math.log2(3) + 0.5) / ideal)


def test_sndcg_missing_values_unlabeled():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2, 3], rating=[5.0, np.nan, 1.0])
    val = SignedNDCG(threshold=4, weight=PAPER_WEIGHT).measure_list(recs, truth)
    assert val == approx(1 - 0.5)


def test_sndcg_custom_field():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2, 3], label=[-1, 1, 0])
    val = SignedNDCG(threshold=1, neg_threshold=0, field="label", weight=PAPER_WEIGHT).measure_list(
        recs, truth
    )
    assert val == approx((1 / math.log2(3) - 1) / 1)


def test_sndcg_no_positives():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 2], rating=[1.0, 2.0])
    assert SignedNDCG(threshold=4).measure_list(recs, truth) == 0.0


def test_sndcg_empty_recs():
    recs = ItemList(ordered=True)
    _recs, truth = example_lists()
    assert SignedNDCG(threshold=4).measure_list(recs, truth) == approx(0.0)


def test_sndcg_empty_truth_warns_and_returns_nan():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList(ordered=True)

    with warns(DataWarning):
        val = SignedNDCG(threshold=4).measure_list(recs, truth)

    assert np.isnan(val)


def test_sndcg_missing_field_raises():
    recs = ItemList([1, 2, 3], ordered=True)
    truth = ItemList([1, 3])

    with raises(KeyError, match="test items have no field rating"):
        SignedNDCG(threshold=4).measure_list(recs, truth)


def test_sndcg_unordered_raises():
    recs = ItemList([1, 2, 3])
    truth = ItemList([1, 3], rating=[5.0, 1.0])

    with raises(TypeError, match="not ordered"):
        SignedNDCG(threshold=4).measure_list(recs, truth)
    with raises(ValueError, match="ordered"):
        SignedNDCG(2, threshold=4).measure_list(recs, truth)


@mark.parametrize("gamma", [-0.5, math.inf, -math.inf, math.nan])
def test_sndcg_bad_gamma(gamma):
    with raises(ValueError, match="gamma"):
        SignedNDCG(threshold=4, gamma=gamma)


@mark.parametrize("threshold", [math.inf, -math.inf, math.nan])
def test_sndcg_bad_threshold(threshold):
    with raises(ValueError, match="threshold must be finite"):
        SignedNDCG(threshold=threshold)


@mark.parametrize("neg_threshold", [math.inf, -math.inf, math.nan])
def test_sndcg_bad_neg_threshold(neg_threshold):
    with raises(ValueError, match="neg_threshold must be finite"):
        SignedNDCG(threshold=4, neg_threshold=neg_threshold)


def test_sndcg_neg_threshold_above_threshold():
    with raises(ValueError, match="greater than threshold"):
        SignedNDCG(threshold=4, neg_threshold=4.5)


def test_sndcg_zero_gamma_allowed():
    assert SignedNDCG(threshold=4, gamma=0).gamma == 0


@st.composite
def signed_lists(draw):
    items = draw(st.lists(integer_ids(), min_size=1, max_size=100, unique=True))
    n_recs = draw(st.integers(0, len(items)))
    order = draw(st.permutations(items))
    test_items = draw(st.lists(st.sampled_from(items), min_size=1, unique=True))
    ratings = draw(
        st.lists(
            st.sampled_from([0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0]),
            min_size=len(test_items),
            max_size=len(test_items),
        )
    )
    recs = ItemList(order[:n_recs], ordered=True)
    truth = ItemList(test_items, rating=ratings)
    return recs, truth


@given(
    signed_lists(),
    st.integers(1, 100),
    st.floats(0, 10, allow_nan=False),
    st.sampled_from([1.0, 3.0, 3.5, 4.0, 5.0]),
)
def test_sndcg_matches_reference(lists, n, gamma, threshold):
    recs, truth = lists
    ratings = truth.field("rating")
    assert ratings is not None
    pos = set(truth.ids()[ratings >= threshold].tolist())
    neg = set(truth.ids()[ratings < threshold].tolist())

    expected = reference_sndcg_at_k(recs.ids().tolist(), pos, neg, k=n, gamma=gamma)
    metric = SignedNDCG(n, threshold=threshold, gamma=gamma, weight=PAPER_WEIGHT)
    assert metric.measure_list(recs, truth) == approx(expected)


@given(signed_lists(), st.one_of(st.none(), st.integers(1, 100)), st.booleans())
def test_sndcg_no_negatives_is_ndcg(lists, n, offset):
    recs, truth = lists
    weight = LogRankWeight(offset=1) if offset else LogRankWeight()
    positive = ItemList(truth.ids(), rating=np.full(len(truth), 5.0))

    signed = SignedNDCG(n, threshold=4, weight=weight).measure_list(recs, positive)
    plain = NDCG(n, weight=weight).measure_list(recs, positive)
    assert signed == approx(plain)


@given(signed_lists(), st.one_of(st.none(), st.integers(1, 100)))
def test_sndcg_zero_gamma_is_ndcg_of_positives(lists, n):
    recs, truth = lists
    ratings = truth.field("rating")
    assert ratings is not None
    positive = truth[ratings >= 4]

    signed = SignedNDCG(n, threshold=4, gamma=0).measure_list(recs, truth)
    if len(positive) == 0:
        assert signed == 0.0
    else:
        assert signed == approx(NDCG(n).measure_list(recs, positive))


@given(signed_lists(), st.one_of(st.none(), st.integers(1, 100)), st.floats(0, 10))
def test_sndcg_bounds(lists, n, gamma):
    recs, truth = lists
    val = SignedNDCG(n, threshold=4, gamma=gamma).measure_list(recs, truth)
    assert isinstance(val, float)
    assert val <= 1.0 + 1e-12
    assert val >= -gamma * len(recs) - 1e-9


def test_sndcg_collector():
    recs, truth = example_lists()
    mc = MeasurementCollector()
    mc.add_metric(SignedNDCG(5, threshold=4, weight=PAPER_WEIGHT))
    mc.add_metric(NDCG(5, weight=PAPER_WEIGHT))
    mc.add_list_measurement(recs, truth, user=1)
    mc.add_list_measurement(ItemList([1, 6, 3], ordered=True), truth, user=2)

    summ = mc.summary_metrics()
    assert summ["SignedNDCG@5.n"] == 2
    assert summ["SignedNDCG@5.mean"] == approx((0.20573 + 1.0) / 2, abs=1e-5)
    assert summ["NDCG@5.mean"] < 1.0
