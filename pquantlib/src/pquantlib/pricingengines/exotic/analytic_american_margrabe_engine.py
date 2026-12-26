"""AnalyticAmericanMargrabeEngine — American exchange option.

# C++ parity:
# ql/pricingengines/exotic/analyticamericanmargrabeengine.{hpp,cpp} (v1.43).

Reference: W. Margrabe, "The Value of an American Option to Exchange One
Asset for Another", Journal of Finance 33, 177-186.

An American exchange option is an American *single-asset* call on the
ratio: spot ``q1*S1``, strike ``q2*S2``, dividend yield ``q_1``,
risk-free rate ``q_2``, volatility ``sqrt(var/t)`` with
``var = var1 + var2 - 2*rho*sd1*sd2``.  That process starts on the
evaluation date, and :class:`BjerksundStenslandApproximationEngine` prices the
call.

This engine fills ``value`` and nothing else, so every Greek accessor on
the instrument raises — same as C++.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.exercise import AmericanExercise, Exercise
from pquantlib.instruments.margrabe_option import (
    MargrabeOptionArguments,
    MargrabeOptionResults,
)
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import ieee
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import NullPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import (
    BjerksundStenslandApproximationEngine,
)
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import (
    BlackConstantVol,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar


class AnalyticAmericanMargrabeEngine(GenericEngine[MargrabeOptionArguments, MargrabeOptionResults]):
    """Bjerksund-Stensland approximation for the American exchange option.

    # C++ parity: ``AnalyticAmericanMargrabeEngine``.

    Args:
        process1: GBSM process of the first (received) asset.
        process2: GBSM process of the second (delivered) asset.
        correlation: Correlation between the two Brownian drivers.
    """

    def __init__(
        self,
        process1: GeneralizedBlackScholesProcess,
        process2: GeneralizedBlackScholesProcess,
        correlation: float,
    ) -> None:
        super().__init__(MargrabeOptionArguments(), MargrabeOptionResults())
        self._process1: GeneralizedBlackScholesProcess = process1
        self._process2: GeneralizedBlackScholesProcess = process2
        self._rho: float = correlation
        process1.register_with(self)
        process2.register_with(self)

    def calculate(self) -> None:
        """# C++ parity: ``AnalyticAmericanMargrabeEngine::calculate``."""
        args = self._arguments
        results = self._results

        exercise = args.exercise
        assert exercise is not None
        qassert.require(exercise.type() == Exercise.Type.American, "not an American option")
        qassert.require(isinstance(exercise, AmericanExercise), "not an American option")
        qassert.require(isinstance(args.payoff, NullPayoff), "not a null payoff")

        quantity1 = args.q1
        quantity2 = args.q2
        assert quantity1 is not None
        assert quantity2 is not None

        last_date = exercise.last_date()
        today = ObservableSettings().evaluation_date_or_today()
        rf_ts = self._process1.risk_free_rate()
        rfdc = rf_ts.day_counter()
        t = rfdc.year_fraction(rf_ts.reference_date(), last_date)

        s1 = self._process1.state_variable().value()
        s2 = self._process2.state_variable().value()

        spot = SimpleQuote(quantity1 * s1)
        payoff = PlainVanillaPayoff(OptionType.Call, quantity2 * s2)

        dividend_discount1 = self._process1.dividend_yield().discount(last_date)
        q1 = -ieee.log(dividend_discount1) / t
        dividend_discount2 = self._process2.dividend_yield().discount(last_date)
        q2 = -ieee.log(dividend_discount2) / t

        # The synthetic single-asset process: asset-1 yield becomes the
        # dividend yield, asset-2 yield becomes the risk-free rate.
        q_ts = FlatForward.from_rate(today, q1, rfdc)
        r_ts = FlatForward.from_rate(today, q2, rfdc)

        variance1 = self._process1.black_volatility().black_variance(last_date, s1)
        variance2 = self._process2.black_volatility().black_variance(last_date, s2)
        variance = variance1 + variance2 - 2.0 * self._rho * ieee.sqrt(variance1) * ieee.sqrt(variance2)
        volatility = ieee.sqrt(variance / t)
        vol_ts = BlackConstantVol(
            reference_date=today,
            calendar=NullCalendar(),
            day_counter=rfdc,
            volatility=volatility,
        )

        process = BlackScholesMertonProcess(
            x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=vol_ts
        )
        option = VanillaOption(payoff, exercise)
        option.set_pricing_engine(BjerksundStenslandApproximationEngine(process))
        results.value = option.npv()


__all__ = ["AnalyticAmericanMargrabeEngine"]
