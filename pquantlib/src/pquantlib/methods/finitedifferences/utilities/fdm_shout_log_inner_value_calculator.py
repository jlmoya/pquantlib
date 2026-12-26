"""FdmShoutLogInnerValueCalculator — exercise value of a shout option.

# C++ parity: ql/methods/finitedifferences/utilities/fdmshoutloginnervaluecalculator.{hpp,cpp}
# @ v1.43 (6b57206e0).

Shouting at time ``t`` locks in the intrinsic value while keeping the
optionality alive to maturity, so the exercise value is::

    fwd    = s_t * q(t, T) / d(t, T)
    stdDev = blackForwardVol(t, T, s_t) * sqrt(T - t)
    npv    = blackFormula(type, s_t, fwd, stdDev, d(t, T))     # strike == s_t
    spot   = s_t - escrowedDividendAdj.dividendAdjustment(t)
    value  = max(0, npv + intrinsic(spot) * d(t, T))

Note the Black *strike* is ``s_t`` itself, not the payoff strike — the
already-locked intrinsic is added separately, discounted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import final

from pquantlib.math import ieee
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpIterator,
)
from pquantlib.methods.finitedifferences.utilities.escrowed_dividend_adjustment import (
    EscrowedDividendAdjustment,
)
from pquantlib.methods.finitedifferences.utilities.fdm_inner_value_calculator import (
    FdmInnerValueCalculator,
)
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVolTermStructure,
)


@final
class FdmShoutLogInnerValueCalculator(FdmInnerValueCalculator):
    """Inner value of a shout option on a log-spot grid.

    # C++ parity: ``class FdmShoutLogInnerValueCalculator : public
    # FdmInnerValueCalculator``.
    """

    __slots__ = (
        "_black_volatility",
        "_direction",
        "_escrowed_dividend_adj",
        "_maturity",
        "_mesher",
        "_payoff",
    )

    def __init__(
        self,
        black_volatility: BlackVolTermStructure,
        escrowed_dividend_adj: EscrowedDividendAdjustment,
        maturity: float,
        payoff: PlainVanillaPayoff,
        mesher: FdmMesher,
        direction: int,
    ) -> None:
        self._black_volatility: BlackVolTermStructure = black_volatility
        self._escrowed_dividend_adj: EscrowedDividendAdjustment = escrowed_dividend_adj
        self._maturity: float = maturity
        self._payoff: PlainVanillaPayoff = payoff
        self._mesher: FdmMesher = mesher
        self._direction: int = direction

    def inner_value(self, iterator: FdmLinearOpIterator, t: float) -> float:
        """Shout-exercise value at the node.

        # C++ parity: ``FdmShoutLogInnerValueCalculator::innerValue``.
        """
        return self._inner_value_at(t)(iterator)

    def _inner_value_at(self, t: float) -> Callable[[FdmLinearOpIterator], float]:
        qf = self._escrowed_dividend_adj.dividend_yield().discount(
            self._maturity
        ) / self._escrowed_dividend_adj.dividend_yield().discount(t)

        df = self._escrowed_dividend_adj.risk_free_rate().discount(
            self._maturity
        ) / self._escrowed_dividend_adj.risk_free_rate().discount(t)

        root_t = ieee.sqrt(self._maturity - t)
        adjustment = self._escrowed_dividend_adj.dividend_adjustment(t)
        option_type = self._payoff.option_type()
        strike = self._payoff.strike()

        def value(iterator: FdmLinearOpIterator) -> float:
            s_t = ieee.exp(self._mesher.location(iterator, self._direction))
            fwd = s_t * qf / df
            std_dev = self._black_volatility.black_forward_vol_at_time(t, self._maturity, s_t) * root_t
            npv = black_formula(option_type, s_t, fwd, std_dev, df)
            spot = s_t - adjustment
            intrinsic = spot - strike if option_type == OptionType.Call else strike - spot
            return max(0.0, npv + intrinsic * df)

        return value

    def avg_inner_value(self, iterator: FdmLinearOpIterator, t: float) -> float:
        """Same as :meth:`inner_value`.

        # C++ parity: ``FdmShoutLogInnerValueCalculator::avgInnerValue``.
        """
        return self.inner_value(iterator, t)


__all__ = ["FdmShoutLogInnerValueCalculator"]
