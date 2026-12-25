"""RecursiveLossModel — Andersen-Sidenius-Basu recursive loss distribution.

# C++ parity: ql/experimental/credit/recursivelossmodel.hpp (v1.43).

Default loss model for a pool that is heterogeneous in default probabilities,
notionals and recovery rates; the latent model gives the correlations. The
recursion is described in Andersen, Sidenius and Basu, "All your hedges in one
basket", Risk, November 2003, pages 67-72. With a copula other than the
Gaussian one it is only an approximation (see the remark on page 68).

# C++ parity: ``lossDistribution`` puts the ``i``-th attainable loss at
# ``i * lossUnit``. That is its size only if every multiple of the loss unit can
# be attained, so percentiles and shortfalls of a heterogeneous pool are off in
# C++ and here; the expected tranche loss uses the true sizes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.saddlepoint_loss_model import remaining_probabilities
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines._ieee_arithmetic import div

if TYPE_CHECKING:
    from pquantlib.experimental.credit.basket import Basket
    from pquantlib.time.date import Date


def tranche_loss(loss: float, attach_amount: float, detach_amount: float) -> float:
    """The part of a portfolio loss that a tranche bears."""
    return min(max(loss - attach_amount, 0.0), detach_amount - attach_amount)


def tranche_expected_shortfall(
    distribution: dict[float, float],
    attach_amount: float,
    detach_amount: float,
    perctl: float,
) -> float | None:
    """Expected shortfall from a cumulative loss distribution.

    ``None`` if no point of the distribution reaches the percentile.

    # C++ parity: recursivelossmodel.hpp:265-299 and, word for word,
    # binomiallossmodel.hpp:377-409.

    # C++ parity divergence: C++ steps out of the map, which is undefined, when
    # the first or the last point is the one that reaches the percentile.
    """
    points = list(distribution.items())
    i_next = next((i for i, (_, p) in enumerate(points) if p >= perctl), len(points))
    if i_next == len(points):
        return None
    qassert.require(
        0 < i_next < len(points) - 1,
        "expected shortfall undefined: percentile at an end of the loss distribution",
    )
    losses = [tranche_loss(x, attach_amount, detach_amount) for x, _ in points]
    cumulated = [p for _, p in points]

    loss_next, loss_here = losses[i_next], losses[i_next - 1]
    val = loss_next - (cumulated[i_next] - perctl) * (loss_next - loss_here) / (
        cumulated[i_next] - cumulated[i_next - 1]
    )
    suma = (cumulated[i_next] - perctl) * (loss_next + val) * 0.5
    for i in range(i_next + 1, len(points)):
        suma += 0.5 * (losses[i - 1] + losses[i]) * (cumulated[i] - cumulated[i - 1])
    return div(suma, 1.0 - perctl)


def interpolated_loss(distribution: dict[float, float], perctl: float) -> float:
    """Portfolio loss at a percentile, linear between the attainable losses.

    # C++ parity: recursivelossmodel.hpp:245-255 and binomiallossmodel.hpp:357-365.

    # C++ parity divergence: C++ steps out of the map, which is undefined, when
    # the first point is above the percentile or none is.
    """
    points = list(distribution.items())
    i_plus = next((i for i, (_, p) in enumerate(points) if p > perctl), len(points))
    if i_plus == 0:
        return points[0][0]
    qassert.require(i_plus < len(points), "percentile above the loss distribution")
    x_min, val_min = points[i_plus - 1]
    x_plus, val_plus = points[i_plus]
    return x_plus - (x_plus - x_min) * (val_plus - perctl) / (val_plus - val_min)


class RecursiveLossModel:
    """Recursive STCDO default loss model.

    # C++ parity: ``template<class copulaPolicy> class RecursiveLossModel``
    # (recursivelossmodel.hpp:47-125).

    The copula policy arrives inside the :class:`ConstantLossLatentmodel`.

    Args:
        m: the constant-recovery default latent model.
        n_buckets: how many loss units make up the smallest loss given default.
    """

    __slots__ = (
        "_attach_amount",
        "_basket",
        "_copula",
        "_detach_amount",
        "_loss_unit",
        "_n_buckets",
        "_notional",
        "_notionals",
        "_remaining_bskt_size",
        "_wk",
    )

    def __init__(self, m: ConstantLossLatentmodel, n_buckets: int = 1) -> None:
        self._copula = m
        self._n_buckets = n_buckets
        self._basket: Basket | None = None
        self._wk: list[float] = []
        self._loss_unit: float = 0.0
        self._attach_amount: float = 0.0
        self._detach_amount: float = 0.0
        self._notional: float = 0.0
        self._remaining_bskt_size: int = 0
        self._notionals: list[float] = []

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
        """Re-read every basket-derived cache.

        # C++ parity: recursivelossmodel.hpp:190-212. The loss multiples are
        # appended and never cleared, so a model that is given a second basket
        # keeps the multiples of the first one.

        # C++ parity divergence: C++ dereferences the end of an empty range if
        # no name can lose anything.
        """
        basket = self.basket()
        self._notionals = basket.notionals()
        self._notional = basket.remaining_notional()
        self._attach_amount = basket.attachment_amount()
        self._detach_amount = basket.detachment_amount()
        self._remaining_bskt_size = len(self._notionals)
        self._copula.reset_basket(basket)

        recoveries = self._copula.recoveries()
        lgds = [
            self._notionals[i] * (1.0 - recoveries[i]) for i in range(self._remaining_bskt_size)
        ]
        losing = [x for x in lgds if x != 0.0]
        qassert.require(len(losing) > 0, "no name of the basket has a loss given default")
        self._loss_unit = div(min(losing), float(self._n_buckets))
        self._wk.extend(float(math.floor(x / self._loss_unit + 0.5)) for x in lgds)

    # ---- the model -------------------------------------------------------

    def expected_tranche_loss(self, d: Date) -> float:
        """# C++ parity: recursivelossmodel.hpp:130-175."""
        probs = remaining_probabilities(self.basket(), d)
        inv_probs = [self._copula.inverse_cumulative_y(p, i) for i, p in enumerate(probs)]
        return self._copula.integrated_expected_value(
            lambda v1: self._expected_conditional_loss_inv_p(inv_probs, v1)
        )

    def loss_probability(self, d: Date) -> list[float]:
        """Probability of each attainable loss, smallest loss first.

        # C++ parity: recursivelossmodel.hpp:177-186.
        """
        probs = remaining_probabilities(self.basket(), d)
        return self._copula.integrated_expected_value_v(
            lambda v1: self._conditional_loss_prob(probs, v1)
        )

    def loss_distribution(self, d: Date) -> dict[float, float]:
        """Cumulative loss distribution, loss to probability.

        # C++ parity: recursivelossmodel.hpp:215-227.
        """
        distrib: dict[float, float] = {}
        total = 0.0
        for i, value in enumerate(self.loss_probability(d)):
            distrib.setdefault(i * self._loss_unit, total + value)
            total += value
        return distrib

    def percentile(self, d: Date, percentile: float) -> float:
        """Tranche loss at a percentile.

        # C++ parity: recursivelossmodel.hpp:232-259. At the percentiles 0 and
        # 1 C++ returns a probability of the distribution instead of a loss.
        """
        dist = self.loss_distribution(d)
        points = list(dist.items())
        if points[0][1] >= 1.0:
            return points[0][0]
        # deterministic case (e.g. date requested is todays date)
        if len(points) == 1:
            return points[0][0]
        if percentile == 1.0:
            return points[-1][1]
        if percentile == 0.0:
            return points[0][1]
        return tranche_loss(
            interpolated_loss(dist, percentile), self._attach_amount, self._detach_amount
        )

    def expected_shortfall(self, d: Date, perctl: float) -> float:
        """Expected tranche loss beyond a percentile.

        # C++ parity: recursivelossmodel.hpp:261-299, which returns 0 when the
        # distribution does not reach the percentile.
        """
        if d == ObservableSettings().evaluation_date_or_today():
            return 0.0
        shortfall = tranche_expected_shortfall(
            self.loss_distribution(d), self._attach_amount, self._detach_amount, perctl
        )
        return 0.0 if shortfall is None else shortfall

    # ---- conditional on the market factor --------------------------------

    def _recursion(self, cond_probs: Sequence[float]) -> list[tuple[float, float]]:
        """Attainable losses, in loss units, with their probabilities.

        # C++ parity: recursivelossmodel.hpp:301-394, equation 10 on page 68.
        """
        distribution = {0.0: 1.0}
        for i_name, p_def in enumerate(cond_probs):
            updated: dict[float, float] = {}
            for loss, prob in distribution.items():
                updated[loss] = updated.get(loss, 0.0) + prob * (1.0 - p_def)
                defaulted = loss + self._wk[i_name]
                updated[defaulted] = updated.get(defaulted, 0.0) + prob * p_def
            distribution = updated
        return sorted(distribution.items())

    def _expected_conditional_loss_inv_p(
        self, inv_probs: Sequence[float], mkt_factor: Sequence[float]
    ) -> float:
        """Expected tranche loss given the market factor.

        # C++ parity: recursivelossmodel.hpp:436-466.
        """
        cond_probs = [
            self._copula.conditional_default_probability_inv_p(inv_probs[i], i, mkt_factor)
            for i in range(self._remaining_bskt_size)
        ]
        exp_loss = 0.0
        for multiple, prob in self._recursion(cond_probs):
            loss = tranche_loss(
                multiple * self._loss_unit, self._attach_amount, self._detach_amount
            )
            exp_loss += loss * prob
        return exp_loss

    def _conditional_loss_prob(
        self, probs: Sequence[float], mkt_factor: Sequence[float]
    ) -> list[float]:
        """# C++ parity: recursivelossmodel.hpp:468-490."""
        cond_probs = [
            self._copula.conditional_default_probability(probs[i], i, mkt_factor)
            for i in range(self._remaining_bskt_size)
        ]
        return [prob for _, prob in self._recursion(cond_probs)]


__all__ = ["RecursiveLossModel"]
