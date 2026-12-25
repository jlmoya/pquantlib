"""BinomialLossModel — O'Kane's adjusted-binomial loss distribution.

# C++ parity: ql/experimental/credit/binomiallossmodel.hpp (v1.43).

Approximates the portfolio loss distribution, conditional on the market
factors, by a binomial adjusted to the first two moments of the true one. See
Dominic O'Kane, "Approximating Independent Loss Distributions with an Adjusted
Binomial Distribution", EDHEC, 2007, and "Modelling single name and multi-name
credit derivatives", section 18.5.2, Wiley Finance, 2008.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.recursive_loss_model import (
    interpolated_loss,
    tranche_expected_shortfall,
    tranche_loss,
)
from pquantlib.experimental.credit.saddlepoint_loss_model import remaining_probabilities
from pquantlib.math.constants import QL_EPSILON
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines._ieee_arithmetic import div

if TYPE_CHECKING:
    from pquantlib.experimental.credit.basket import Basket
    from pquantlib.time.date import Date


def _total(values: Sequence[float]) -> float:
    """``std::accumulate``; the built-in ``sum`` compensates the rounding."""
    total = 0.0
    for x in values:
        total += x
    return total


def _inner_product(xs: Sequence[float], ys: Sequence[float]) -> float:
    total = 0.0
    for x, y in zip(xs, ys, strict=True):
        total += x * y
    return total


class BinomialLossModel:
    """Binomial defaultable-basket loss model.

    # C++ parity: ``template<class LLM> class BinomialLossModel``
    # (binomiallossmodel.hpp:60-138).

    The only latent model of QuantLib with the ``conditionalRecovery`` overload
    this model calls is the constant-loss one, whatever its copula policy.

    Args:
        copula: the constant-recovery default latent model.
    """

    __slots__ = ("_attach_amount", "_basket", "_copula", "_detach_amount")

    def __init__(self, copula: ConstantLossLatentmodel) -> None:
        self._copula = copula
        self._basket: Basket | None = None
        self._attach_amount: float = 0.0
        self._detach_amount: float = 0.0

    # ---- basket wiring ---------------------------------------------------

    def set_basket(self, basket: object) -> None:
        """# C++ parity: ``DefaultLossModel::setBasket`` + ``resetModel``."""
        from pquantlib.experimental.credit.basket import Basket as _Basket  # noqa: PLC0415

        qassert.require(isinstance(basket, _Basket), "not a Basket")
        assert isinstance(basket, _Basket)
        self._basket = basket
        self.reset_model()

    def basket(self) -> Basket:
        qassert.require(self._basket is not None, "No portfolio basket set.")
        assert self._basket is not None
        return self._basket

    def reset_model(self) -> None:
        """# C++ parity: binomiallossmodel.hpp:67-74."""
        basket = self.basket()
        self._attach_amount = basket.attachment_amount()
        self._detach_amount = basket.detachment_amount()
        self._copula.reset_basket(basket)

    # ---- the model -------------------------------------------------------

    def expected_distribution(self, d: Date) -> list[float]:
        """Probability of each of the :meth:`loss_points`.

        # C++ parity: binomiallossmodel.hpp:80-94.
        """
        notionals = self.basket().notionals()
        inv_probs = self._inverted_probabilities(d)
        return self._copula.integrated_expected_value_v(
            lambda v1: self.loss_probability(d, notionals, inv_probs, v1)
        )

    def loss_points(self, d: Date) -> list[float]:
        """The attainable losses: 0 to all names times the average loss.

        # C++ parity: binomiallossmodel.hpp:271-289.
        """
        basket = self.basket()
        notionals = basket.notionals()
        ave_loss_frct = self._copula.integrated_expected_value(
            lambda v1: self.average_loss(d, notionals, v1)
        )
        outs_not = basket.remaining_notional()
        return [i * ave_loss_frct * outs_not for i in range(basket.remaining_size() + 1)]

    def loss_distribution(self, d: Date) -> dict[float, float]:
        """Cumulative loss distribution, loss to probability.

        # C++ parity: binomiallossmodel.hpp:328-343.
        """
        distrib: dict[float, float] = {}
        total = 0.0
        for point, value in zip(self.loss_points(d), self.expected_distribution(d), strict=True):
            # capped, some situations giving a very small probability over 1
            distrib.setdefault(point, min(total + value, 1.0))
            total += value
        return distrib

    def percentile(self, d: Date, perc: float) -> float:
        """Tranche loss at a percentile.

        # C++ parity: binomiallossmodel.hpp:345-370. C++ returns the loss of
        # the whole portfolio, not of the tranche, at the percentile 1 and
        # where the first point already reaches the percentile.
        """
        dist = self.loss_distribution(d)
        points = list(dist.items())
        if points[0][1] >= perc:
            return points[0][0]
        # deterministic case (e.g. date requested is todays date)
        if len(points) == 1:
            return points[0][0]
        if perc == 1.0:
            return points[-1][0]
        return tranche_loss(
            interpolated_loss(dist, perc), self._attach_amount, self._detach_amount
        )

    def expected_shortfall(self, d: Date, perctl: float) -> float:
        """Expected tranche loss beyond a percentile.

        # C++ parity: binomiallossmodel.hpp:372-411.
        """
        if d == ObservableSettings().evaluation_date_or_today():
            return 0.0
        shortfall = tranche_expected_shortfall(
            self.loss_distribution(d), self._attach_amount, self._detach_amount, perctl
        )
        qassert.require(shortfall is not None, "Binomial model fails to calculate ESF.")
        assert shortfall is not None
        return shortfall

    def expected_tranche_loss(self, d: Date) -> float:
        """# C++ parity: binomiallossmodel.hpp:311-325."""
        loss_vals = self.loss_points(d)
        notionals = self.basket().notionals()
        inv_probs = self._inverted_probabilities(d)
        return self._copula.integrated_expected_value(
            lambda v1: self.cond_tranche_loss(d, loss_vals, notionals, inv_probs, v1)
        )

    # ---- conditional on the market factors -------------------------------

    def average_loss(
        self, d: Date, remaining_nots: Sequence[float], mkt_factors: Sequence[float]
    ) -> float:
        """Average loss per credit, as a fraction of the basket.

        # C++ parity: binomiallossmodel.hpp:246-269.
        """
        fractional_el = self.exp_conditional_lgd(d, mkt_factors)
        return _inner_product(fractional_el, remaining_nots) / (
            self.basket().remaining_size() * _total(remaining_nots)
        )

    def cond_tranche_loss(
        self,
        d: Date,
        loss_vals: Sequence[float],
        bskt_nots: Sequence[float],
        uncond_def_probs_inv: Sequence[float],
        mkt_factors: Sequence[float],
    ) -> float:
        """# C++ parity: binomiallossmodel.hpp:291-309."""
        cond_l_prob = self.loss_probability(d, bskt_nots, uncond_def_probs_inv, mkt_factors)
        suma = 0.0
        for prob, loss in zip(cond_l_prob, loss_vals, strict=True):
            suma += prob * tranche_loss(loss, self._attach_amount, self._detach_amount)
        return suma

    def exp_conditional_lgd(self, d: Date, mkt_factors: Sequence[float]) -> list[float]:
        """# C++ parity: binomiallossmodel.hpp:111-121."""
        return [
            1.0 - self._copula.conditional_recovery(d, i, mkt_factors)
            for i in range(self.basket().remaining_size())
        ]

    def loss_probability(
        self,
        d: Date,
        bskt_nots: Sequence[float],
        uncond_def_prob_inv: Sequence[float],
        mkt_factors: Sequence[float],
    ) -> list[float]:
        """Loss density conditional on the market factors, one entry per loss point.

        # C++ parity: binomiallossmodel.hpp:146-242.
        """
        bskt_size = self.basket().remaining_size()
        fractional_el = self.exp_conditional_lgd(d, mkt_factors)
        lgds_left = [x * y for x, y in zip(fractional_el, bskt_nots, strict=True)]
        avg_lgd = _total(lgds_left) / bskt_size
        cond_def_prob = [
            self._copula.conditional_default_probability_inv_p(p, j, mkt_factors)
            for j, p in enumerate(uncond_def_prob_inv)
        ]
        # of the full portfolio:
        avg_prob = (
            0.0  # only if all are 0
            if avg_lgd <= QL_EPSILON
            else _inner_product(cond_def_prob, lgds_left) / (avg_lgd * bskt_size)
        )
        m = avg_prob * bskt_size
        floor_ave_prob = min(float(bskt_size - 1), float(math.floor(m)))
        ceil_ave_prob = floor_ave_prob + 1.0
        # nu_A
        variance_binom = avg_prob * (1.0 - avg_prob) / bskt_size
        # nu_E
        variance = (
            0.0
            if avg_lgd <= QL_EPSILON
            else _inner_product(
                [p * (1.0 - p) for p in cond_def_prob], [x * x for x in lgds_left]
            )
            / (bskt_size * bskt_size * avg_lgd * avg_lgd)
        )
        sum_aves = -math.pow(ceil_ave_prob - m, 2.0) - (
            math.pow(floor_ave_prob - m, 2.0) - math.pow(ceil_ave_prob, 2.0)
        ) * (ceil_ave_prob - m)
        # 0/0 without any default; the density below does not read it then.
        alpha = div(variance * bskt_size + sum_aves, variance_binom * bskt_size + sum_aves)

        density = [0.0] * (bskt_size + 1)
        if avg_prob >= 1.0 - QL_EPSILON:
            density[bskt_size] = 1.0
        elif avg_prob <= QL_EPSILON:
            density[0] = 1.0
        else:
            probs_ratio = avg_prob / (1.0 - avg_prob)
            density[0] = math.pow(1.0 - avg_prob, float(bskt_size))
            for i in range(1, bskt_size + 1):  # recursive to avoid factorial
                density[i] = density[i - 1] * probs_ratio * (bskt_size - i + 1.0) / i
            # redistribute probability:
            density = [x * alpha for x in density]
            # adjust average
            epsilon = (1.0 - alpha) * (ceil_ave_prob - m)
            epsilon_plus = 1.0 - alpha - epsilon
            density[int(floor_ave_prob)] += epsilon
            density[int(ceil_ave_prob)] += epsilon_plus
        return density

    def _inverted_probabilities(self, d: Date) -> list[float]:
        probs = remaining_probabilities(self.basket(), d)
        return [self._copula.inverse_cumulative_y(p, i) for i, p in enumerate(probs)]


__all__ = ["BinomialLossModel"]
