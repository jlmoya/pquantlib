"""GaussianLHPLossModel — large homogeneous pool with a Gaussian copula.

# C++ parity: ql/experimental/credit/gaussianlhplossmodel.{hpp,cpp} (v1.43).

The closed form for the expected loss of a tranche of an infinite pool of equal
names, of Kalemanova, Schmid and Werner, "The Normal Inverse Gaussian
Distribution for Synthetic CDO Pricing", Journal of Derivatives, 2007. The
names of a real basket enter with their average default probability and an
average recovery that keeps the expected loss of the basket.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_key import DefaultProbKey
from pquantlib.experimental.credit.recovery_rate_quote import RecoveryRateQuote
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModel
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.bivariate_normal_distribution import (
    BivariateCumulativeNormalDistribution,
)
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
)
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.ieee import divide, sqrt
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date


class GaussianLHPLossModel(DefaultLossModel, LatentModel):
    """Large-homogeneous-pool loss model with a single correlation.

    # C++ parity: gaussianlhplossmodel.hpp:62-237. The correlation and the
    # recoveries may be numbers or quotes; the model follows the quotes.
    """

    def __init__(
        self,
        correlation: float | Quote,
        recoveries: Sequence[float | RecoveryRateQuote],
    ) -> None:
        DefaultLossModel.__init__(self)
        self._correlation: Quote = (
            correlation if isinstance(correlation, Quote) else SimpleQuote(correlation)
        )
        weights = [[sqrt(self._correlation.value())] for _ in recoveries]
        LatentModel.__init__(self, weights, GaussianCopulaPolicy(weights))
        self._recovery_quotes = [
            r if isinstance(r, RecoveryRateQuote) else RecoveryRateQuote(r) for r in recoveries
        ]
        self._phi = CumulativeNormalDistribution()
        self._read_correlation()
        self._correlation.register_with(self)
        for quote in self._recovery_quotes:
            quote.register_with(self)

    def _read_correlation(self) -> None:
        correlation = self._correlation.value()
        self._sqrt1_minus_correlation = sqrt(1.0 - correlation)
        self._beta = sqrt(correlation)
        self._biphi = BivariateCumulativeNormalDistribution(-self._beta)

    def update(self) -> None:
        """Read the correlation again and tell the instruments on the basket."""
        self._read_correlation()
        self._notify_basket()

    def reset_model(self) -> None:
        """Nothing is kept from the basket."""

    # ---- the average name --------------------------------------------------

    def average_prob(self, d: Date) -> float:
        """Default probability by ``d``, weighted by notional.

        # C++ parity: gaussianlhplossmodel.hpp:158-166.
        """
        probs, notionals = self._probabilities_and_notionals(d)
        total = 0.0
        for p, n in zip(probs, notionals, strict=True):
            total += p * n
        return divide(total, self.basket().remaining_notional(d))

    def average_recovery(self, d: Date) -> float:
        """Recovery weighted by expected default, which depends on ``d``.

        # C++ parity: gaussianlhplossmodel.hpp:177-203.
        """
        probs, notionals = self._probabilities_and_notionals(d)
        weighted = 0.0
        total = 0.0
        for quote, p, n in zip(self._recovery_quotes, probs, notionals, strict=False):
            weighted += quote.value() * (n * p)
            total += n * p
        return 0.0 if total == 0.0 else weighted / total

    def _probabilities_and_notionals(self, d: Date) -> tuple[list[float], list[float]]:
        """# C++ parity divergence: C++ reads beyond the notionals in this case."""
        probs = self.basket().remaining_probabilities(d)
        notionals = self.basket().remaining_notionals(d)
        qassert.require(
            len(probs) == len(notionals),
            "names of the basket default between the evaluation date and the requested date",
        )
        return probs, notionals

    # ---- statistics --------------------------------------------------------

    def expected_tranche_loss(self, d: Date, /) -> float:
        """# C++ parity: gaussianlhplossmodel.hpp:103-120."""
        basket = self.basket()
        remaining_notional = basket.remaining_notional(d)
        return self.expected_tranche_loss_impl(
            remaining_notional,
            self.average_prob(d),
            self.average_recovery(d),
            divide(basket.remaining_attachment_amount(), remaining_notional),
            divide(basket.remaining_detachment_amount(), remaining_notional),
        )

    def expected_tranche_loss_impl(
        self,
        remaining_notional: float,
        prob: float,
        average_rr: float,
        attach_limit: float,
        detach_limit: float,
    ) -> float:
        """The closed form; the limits are fractions of the remaining notional.

        # C++ parity: gaussianlhplossmodel.cpp:85-117 (private there).
        """
        if attach_limit >= detach_limit:
            return 0.0
        if remaining_notional == 0.0:
            return 0.0
        one = 1.0 - 1.0e-12  # the inverse cumulative normal is infinite at 1
        k1 = min(one, divide(attach_limit, 1.0 - average_rr)) + QL_EPSILON
        k2 = min(one, divide(detach_limit, 1.0 - average_rr)) + QL_EPSILON
        if not prob > 0.0:
            return 0.0
        ip = InverseCumulativeNormal.standard_value(prob)
        inv_flight_k1 = self._inv_flight(ip, k1)
        inv_flight_k2 = self._inv_flight(ip, k2)
        return remaining_notional * (
            detach_limit * self._phi(inv_flight_k2)
            - attach_limit * self._phi(inv_flight_k1)
            + (1.0 - average_rr)
            * (self._biphi(ip, -inv_flight_k2) - self._biphi(ip, -inv_flight_k1))
        )

    def _inv_flight(self, ip: float, k: float) -> float:
        inv_k = InverseCumulativeNormal.standard_value(k)
        return divide(ip - self._sqrt1_minus_correlation * inv_k, self._beta)

    def _limits(self, d: Date) -> tuple[float, float, float]:
        """Remaining notional, and the tranche as fractions of it, at most 1."""
        basket = self.basket()
        remaining_notional = basket.remaining_notional(d)
        return (
            remaining_notional,
            min(divide(basket.remaining_attachment_amount(), remaining_notional), 1.0),
            min(divide(basket.remaining_detachment_amount(), remaining_notional), 1.0),
        )

    def prob_over_loss(self, d: Date, remaining_loss_fraction: float, /) -> float:
        """Probability of losing the given fraction of the remaining tranche or more.

        # C++ parity: gaussianlhplossmodel.cpp:119-155.
        """
        qassert.require(remaining_loss_fraction >= 0.0, "Incorrect loss fraction.")
        qassert.require(remaining_loss_fraction <= 1.0, "Incorrect loss fraction.")
        _, attach, detach = self._limits(d)
        portf_fract = attach + remaining_loss_fraction * (detach - attach)
        average_rr = self.average_recovery(d)
        if portf_fract > 1.0 - average_rr:
            return 0.0
        # the probability jumps at no loss, and this one includes the given loss
        if portf_fract <= QL_EPSILON:
            return 1.0
        ip = InverseCumulativeNormal.standard_value(self.average_prob(d))
        return self._phi(self._inv_flight(ip, divide(portf_fract, 1.0 - average_rr)))

    def expected_shortfall(self, d: Date, perctl: float, /) -> float:
        """Expected loss of the tranche beyond a percentile, as an amount.

        # C++ parity: gaussianlhplossmodel.cpp:157-190.
        """
        ptfl_loss_perc = self.percentile_portfolio_loss_fraction(d, perctl)
        remaining_notional, attach, detach = self._limits(d)
        if ptfl_loss_perc >= detach - QL_EPSILON:
            return remaining_notional * (detach - attach)
        max_loss_level = max(attach, ptfl_loss_perc)
        val_a = self.expected_tranche_loss_impl(
            remaining_notional, self.average_prob(d), self.average_recovery(d), max_loss_level, detach
        )
        val_b = self.prob_over_loss(
            d, min(max(divide(max_loss_level - attach, detach - attach), 0.0), 1.0)
        )
        return divide(val_a + (max_loss_level - attach) * remaining_notional * val_b, 1.0 - perctl)

    def percentile_portfolio_loss_fraction(self, d: Date, perctl: float) -> float:
        """Loss of the whole portfolio at a percentile, as a fraction of it.

        # C++ parity: gaussianlhplossmodel.cpp:192-208 (protected there).
        """
        qassert.require(0.0 <= perctl <= 1.0, "Percentile argument out of bounds.")
        if perctl == 0.0:
            return 0.0
        if perctl == 1.0:
            perctl = 1.0 - QL_EPSILON
        ip = InverseCumulativeNormal.standard_value(self.average_prob(d))
        return (1.0 - self.average_recovery(d)) * self._phi(
            divide(
                ip + self._beta * InverseCumulativeNormal.standard_value(perctl),
                self._sqrt1_minus_correlation,
            )
        )

    def percentile(self, d: Date, perctl: float, /) -> float:
        """Loss of the tranche at a percentile, as an amount.

        # C++ parity: gaussianlhplossmodel.hpp:146-156.
        """
        remaining_notional, attach, detach = self._limits(d)
        loss = self.percentile_portfolio_loss_fraction(d, perctl)
        return remaining_notional * min(max(loss - attach, 0.0), detach - attach)

    def expected_recovery(self, d: Date, i_name: int, key: DefaultProbKey, /) -> float:
        del d, key
        return self._recovery_quotes[i_name].value()


__all__ = ["GaussianLHPLossModel"]
