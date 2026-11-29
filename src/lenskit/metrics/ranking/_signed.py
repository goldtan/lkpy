# This file is part of LensKit.
# Copyright (C) 2018-2023 Boise State University.
# Copyright (C) 2023-2026 Drexel University.
# Licensed under the MIT license, see LICENSE.md for details.
# SPDX-License-Identifier: MIT

# ruff: noqa: B008
import math
import os
import warnings
from typing import override

import numpy as np

from lenskit.data import ItemList
from lenskit.diagnostics import DataWarning

from ._base import ListMetric, RankingMetricBase
from ._dcg import fixed_dcg
from ._weighting import LogRankWeight, RankWeight

_warn_skips = (os.path.dirname(os.path.dirname(__file__)),)


class SignedNDCG(ListMetric, RankingMetricBase):
    r"""
    Compute the signed normalized discounted cumulative gain (Signed NDCG).

    Signed NDCG was proposed in *Sign-aware Recommendation Needs Sign-aware
    Evaluation* (`arXiv:2609.33346 <https://arxiv.org/abs/2609.33346>`_).
    Unlike :class:`NDCG`, it distinguishes test items with explicit *negative*
    feedback (e.g. low ratings) from unobserved items, and penalizes lists that
    recommend the negative items.

    Each test item is labeled from the value of its ``field`` (by default, its
    rating): items with a value of at least ``threshold`` are positive
    (:math:`I_u^+`), and items with a value strictly below ``neg_threshold``
    (which defaults to ``threshold``) are negative (:math:`I_u^-`).  Test items
    with values in between or with missing values, and items not in the test
    data, are unlabeled and contribute nothing.  The signed DCG is:

    .. math::
        \mathrm{SDCG}(L,u) = \sum_{i=1}^{|L|} \frac{
            \mathbb{1}[L_i \in I_u^+] - \gamma \mathbb{1}[L_i \in I_u^-]
        }{d(i)}

    It is normalized by the DCG of an ideal list that places
    :math:`\min(|I_u^+|, n)` positive items at the top, as in binary
    :class:`NDCG`.  The result is at most 1 and can be negative; it is 0 when
    the test data has no positive items.  When the test data has no negative
    items, this metric is equal to binary :class:`NDCG` with the same rank
    weight.

    .. note::
        The default rank weight is LensKit's :class:`LogRankWeight`, for
        consistency with :class:`NDCG`; it gives the first two positions the same
        weight.  The original formulation uses the discount
        :math:`\log_2(i+1)`, obtained with ``weight=LogRankWeight(offset=1)``.

    Args:
        n:
            The maximum recommendation list length to consider (longer lists are
            truncated).
        k:
            Deprecated alias for ``n``.
        threshold:
            The minimum value of ``field`` for a test item to be positive.
        neg_threshold:
            Test items with a value of ``field`` below this are negative.  If
            ``None`` (the default), it is the same as ``threshold``, so every
            test item with a value is either positive or negative.  It cannot
            be greater than ``threshold``.
        field:
            The field on the test data containing the values used to label
            items.
        gamma:
            The penalty weight :math:`\gamma` for negative items (finite and
            non-negative).
        weight:
            The rank weighting to use.

    Stability:
        Experimental
    """

    threshold: float
    neg_threshold: float
    field: str
    gamma: float
    weight: RankWeight

    def __init__(
        self,
        n: int | None = None,
        *,
        k: int | None = None,
        threshold: float,
        neg_threshold: float | None = None,
        field: str = "rating",
        gamma: float = 1.0,
        weight: RankWeight = LogRankWeight(),
    ):
        super().__init__(n, k=k)
        if neg_threshold is None:
            neg_threshold = threshold
        if not math.isfinite(threshold):
            raise ValueError("threshold must be finite")
        if not math.isfinite(neg_threshold):
            raise ValueError("neg_threshold must be finite")
        if neg_threshold > threshold:
            raise ValueError("neg_threshold cannot be greater than threshold")
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and non-negative")

        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.field = field
        self.gamma = gamma
        self.weight = weight

    @override
    def measure_list(self, recs: ItemList, test: ItemList) -> float:
        recs = self.truncate(recs)

        if len(test) == 0:
            warnings.warn("test item list is empty", DataWarning, skip_file_prefixes=_warn_skips)
            return np.nan

        values = test.field(self.field)
        if values is None:
            raise KeyError(f"test items have no field {self.field}")
        values = np.asarray(values, dtype=np.float64)

        positive = test[values >= self.threshold]
        negative = test[values < self.neg_threshold]

        n_ideal = len(positive)
        if self.n is not None:
            n_ideal = min(n_ideal, self.n)
        if n_ideal == 0:
            return 0.0

        ranks = recs.ranks()
        if ranks is None:
            raise TypeError("item list is not ordered")

        weights = self.weight.weight(ranks)
        realized = np.sum(weights[recs.isin(positive)]) - self.gamma * np.sum(
            weights[recs.isin(negative)]
        )

        return float(realized / fixed_dcg(n_ideal, self.weight))
