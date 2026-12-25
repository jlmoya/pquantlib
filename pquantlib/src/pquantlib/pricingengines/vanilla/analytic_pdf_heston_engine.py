"""AnalyticPDFHestonEngine — prices any European payoff with the density of the Heston model.

# C++ parity: ql/pricingengines/vanilla/analyticpdfhestonengine.{hpp,cpp} (v1.43).

The price is the discounted integral of the payoff times the density of ``ln(S)``, which
:class:`~pquantlib.methods.finitedifferences.utilities.heston_rnd_calculator.HestonRNDCalculator`
gives in the closed form of Dragulescu and Yakovenko.

Reference: A. Dragulescu, V. Yakovenko, "Probability distribution of returns in the Heston model with
stochastic volatility", arxiv cond-mat/0203046.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import ieee
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.methods.finitedifferences.utilities.heston_rnd_calculator import HestonRNDCalculator
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.option import OptionArguments
from pquantlib.pricingengines.generic_engine import GenericEngine


class AnalyticPDFHestonEngine(GenericEngine[OptionArguments, OneAssetOptionResults]):
    """European engine for arbitrary payoffs under the Heston model.

    # C++ parity: ``class AnalyticPDFHestonEngine``.

    Args:
        model: the Heston model. As in C++ the density uses the parameters of its process.
        gauss_lobatto_eps: absolute tolerance of the Gauss-Lobatto integrals.
        gauss_lobatto_integration_order: the most evaluations that one integral may use.
    """

    def __init__(
        self,
        model: HestonModel,
        gauss_lobatto_eps: float = 1e-6,
        gauss_lobatto_integration_order: int = 10000,
    ) -> None:
        super().__init__(OptionArguments(), OneAssetOptionResults())
        self._model: HestonModel = model
        self._integration_eps: float = gauss_lobatto_eps
        self._max_iterations: int = gauss_lobatto_integration_order
        model.register_with(self)

    def model(self) -> HestonModel:
        return self._model

    def _calculator(self) -> HestonRNDCalculator:
        return HestonRNDCalculator(self._model.process(), self._integration_eps, self._max_iterations)

    def pv(self, x: float, t: float) -> float:
        """Density of ``ln(S)`` at ``x``.

        # C++ parity: ``AnalyticPDFHestonEngine::Pv``.
        """
        return self._calculator().pdf(x, t)

    def cdf(self, s: float, t: float) -> float:
        """Probability that the spot at time ``t`` is below ``s``.

        # C++ parity: ``AnalyticPDFHestonEngine::cdf``.
        """
        return self._calculator().cdf(ieee.log(s), t)

    def _weighted_payoff(self, x_t: float, t: float) -> float:
        """# C++ parity: ``AnalyticPDFHestonEngine::weightedPayoff``."""
        discount = self._model.process().risk_free_rate().discount(t)
        assert self._arguments.payoff is not None
        payoff = self._arguments.payoff(ieee.exp(x_t))
        return payoff * self.pv(x_t, t) * discount if payoff != 0.0 else 0.0

    def calculate(self) -> None:
        """# C++ parity: ``AnalyticPDFHestonEngine::calculate``."""
        exercise = self._arguments.exercise
        assert exercise is not None
        qassert.require(exercise.type() == Exercise.Type.European, "not an European option")

        process = self._model.process()
        t = process.time(exercise.last_date())
        # Eight standard deviations of ln(S) to each side of its mean.
        x_max = 8.0 * ieee.sqrt(
            process.theta * t
            + (process.v0 - process.theta) * (1.0 - ieee.exp(-process.kappa * t)) / process.kappa
        )
        drift = ieee.log(process.s0().value()) + ieee.log(
            process.risk_free_rate().discount(t) / process.dividend_yield().discount(t)
        )

        self._results.reset()
        self._results.value = GaussLobattoIntegral(self._max_iterations, self._integration_eps)(
            lambda x: self._weighted_payoff(x, t), -x_max + drift, x_max + drift
        )

    def update(self) -> None:
        self.notify_observers()


__all__ = ["AnalyticPDFHestonEngine"]
