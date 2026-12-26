# ruff: noqa: N802, N803, N806
# Reason: math-symbol var names (S, X, T, B, e1..e4, g1..g4, mu_, rho_,
# HSMu, HSMu1, X1) match Heynen-Kat 1994 / Haug "Complete Guide" 2nd ed
# notation 1:1 with the C++ source; replacing them with snake_case would
# break the parity with ``analyticpartialtimebarrieroptionengine.cpp``.
"""AnalyticPartialTimeBarrierOptionEngine — Heynen-Kat closed form.

# C++ parity:
# ql/pricingengines/barrier/analyticpartialtimebarrieroptionengine.{hpp,cpp}
# (v1.42.1).

Closed-form pricing for partial-time barrier options under
Black-Scholes dynamics.

Reference: Haug "The Complete Guide to Option Pricing Formulas" 2nd
ed, p. 165 (formulas attributed to Heynen-Kat 1994). The formulas use
the bivariate cumulative normal ``M(a, b, rho)`` evaluated via the
Drezner-1978 approximation.

Knock-in partial-time end barriers are not implemented, as in C++.

For puts, the engine maps to a call via the FX-style put-call
reflection (X_call = S^2/X_put, B_call = S^2/B_put, with a flipped
barrier type, a scale factor X_put/S and exchanged interest rate and
dividend yield). Only the two rates come from the exchanged curves: the
volatility and the times stay those of the process, and a knock-in put
subtracts the knock-out *call* from the European *put*. C++ does so.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOptionArguments,
)
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import ieee
from pquantlib.math.distributions.bivariate_normal_distribution import (
    BivariateCumulativeNormalDistributionDr78,
)
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import (
    AnalyticEuropeanEngine,
)
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency


class AnalyticPartialTimeBarrierOptionEngine(
    GenericEngine[
        PartialTimeBarrierOptionArguments,
        OneAssetOptionResults,
    ]
):
    """Heynen-Kat 1994 closed-form partial-time barrier engine.

    # C++ parity: ``AnalyticPartialTimeBarrierOptionEngine``.

    Currently handles the same matrix of cases as the C++ engine:
    DownOut/UpOut x (Start, EndB1, EndB2) and DownIn/UpIn x Start.
    The four (DownIn, UpIn) x (EndB1, EndB2) combinations raise
    ``LibraryException`` (mirror of QL_FAIL).
    """

    def __init__(self, process: GeneralizedBlackScholesProcess) -> None:
        super().__init__(
            PartialTimeBarrierOptionArguments(), OneAssetOptionResults()
        )
        self._process: GeneralizedBlackScholesProcess = process
        process.register_with(self)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def calculate(self) -> None:
        """# C++ parity: ``calculate()`` (.cpp:101-138).

        Handles the put-call reflection prior to delegating to
        ``_calculate_call``.
        """
        args = self._arguments
        results = self._results

        payoff = args.payoff
        qassert.require(
            isinstance(payoff, PlainVanillaPayoff), "non-plain payoff given"
        )
        assert isinstance(payoff, PlainVanillaPayoff)
        qassert.require(payoff.strike() > 0.0, "strike must be positive")

        spot = self._underlying()
        qassert.require(spot > 0.0, "negative or null underlying given")

        assert args.barrier is not None

        risk_free_rate = self._process.risk_free_rate()
        dividend_yield = self._process.dividend_yield()
        if payoff.option_type() == OptionType.Put:
            spot_sq = spot * spot
            results.value = (
                payoff.strike()
                / spot
                * self._calculate_call(
                    _flip_barrier_type(args.barrier_type),
                    args.barrier_range,
                    ieee.divide(spot_sq, args.barrier),
                    spot_sq / payoff.strike(),
                    risk_free_rate=dividend_yield,
                    dividend_yield=risk_free_rate,
                )
            )
        else:
            results.value = self._calculate_call(
                args.barrier_type,
                args.barrier_range,
                args.barrier,
                payoff.strike(),
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
            )

    # ------------------------------------------------------------------
    # Branch table on (barrier_type, barrier_range)
    # ------------------------------------------------------------------
    def _calculate_call(
        self,
        barrier_type: BarrierType | None,
        barrier_range: PartialBarrierRange | None,
        barrier: float,
        strike: float,
        *,
        risk_free_rate: YieldTermStructure,
        dividend_yield: YieldTermStructure,
    ) -> float:
        """# C++ parity: ``calculate(arguments, payoff, process)`` switch
        table (.cpp:34-99). Branches on (barrier_type, barrier_range)
        to dispatch among CA / CIA / CoB1 / CoB2.
        """
        r = self._zero_rate(risk_free_rate)
        q = self._zero_rate(dividend_yield)

        if barrier_type == BarrierType.DownOut:
            if barrier_range == PartialBarrierRange.Start:
                return self._CA(eta=1, barrier=barrier, strike=strike, r=r, q=q)
            if barrier_range == PartialBarrierRange.EndB1:
                return self._CoB1(barrier=barrier, strike=strike, r=r, q=q)
            if barrier_range == PartialBarrierRange.EndB2:
                return self._CoB2(barrier_type=BarrierType.DownOut, barrier=barrier, strike=strike, r=r, q=q)
            qassert.fail("invalid barrier range")

        if barrier_type == BarrierType.DownIn:
            if barrier_range == PartialBarrierRange.Start:
                return self._CIA(
                    eta=1, barrier=barrier, strike=strike, r=r, q=q
                )
            if barrier_range in (PartialBarrierRange.EndB1, PartialBarrierRange.EndB2):
                qassert.fail("Down-and-in partial-time end barrier is not implemented")
            qassert.fail("invalid barrier range")

        if barrier_type == BarrierType.UpOut:
            if barrier_range == PartialBarrierRange.Start:
                return self._CA(
                    eta=-1, barrier=barrier, strike=strike, r=r, q=q
                )
            if barrier_range == PartialBarrierRange.EndB1:
                return self._CoB1(barrier=barrier, strike=strike, r=r, q=q)
            if barrier_range == PartialBarrierRange.EndB2:
                return self._CoB2(barrier_type=BarrierType.UpOut, barrier=barrier, strike=strike, r=r, q=q)
            qassert.fail("invalid barrier range")

        if barrier_type == BarrierType.UpIn:
            if barrier_range == PartialBarrierRange.Start:
                return self._CIA(
                    eta=-1, barrier=barrier, strike=strike, r=r, q=q
                )
            if barrier_range in (PartialBarrierRange.EndB1, PartialBarrierRange.EndB2):
                qassert.fail("Up-and-in partial-time end barrier is not implemented")
            qassert.fail("invalid barrier range")

        qassert.fail("unknown barrier type")

    # ------------------------------------------------------------------
    # Core closed-form pieces
    # ------------------------------------------------------------------
    def _CA(
        self,
        *,
        eta: int,
        barrier: float,
        strike: float,
        r: float,
        q: float,
    ) -> float:
        """Partial-Time-Start OUT call (eta=+1 down, eta=-1 up).

        # C++ parity: ``CA(eta, barrier, strike, r, q)`` (.cpp:242-264).
        """
        b = r - q
        T = self._residual_time()
        S = self._underlying()
        mu_ = self._mu(strike=strike, b=b)
        rho_ = self._rho()
        e1_ = self._e1(barrier, strike, b)
        e2_ = self._e2(barrier, strike, b)
        e3_ = self._e3(barrier, strike, b)
        e4_ = self._e4(barrier, strike, b)
        HSMu = self._HS(S, barrier, 2 * mu_)
        HSMu1 = self._HS(S, barrier, 2 * (mu_ + 1))

        result = S * ieee.exp((b - r) * T)
        result *= self._M(
            self._d1(strike, b), eta * e1_, eta * rho_
        ) - HSMu1 * self._M(
            self._f1(barrier, strike, b), eta * e3_, eta * rho_
        )
        result -= strike * ieee.exp(-r * T) * (
            self._M(self._d2(strike, b), eta * e2_, eta * rho_)
            - HSMu * self._M(
                self._f2(barrier, strike, b), eta * e4_, eta * rho_
            )
        )
        return result

    def _CIA(
        self,
        *,
        eta: int,
        barrier: float,
        strike: float,
        r: float,
        q: float,
    ) -> float:
        """Partial-Time-Start IN call: vanilla NPV - CA.

        # C++ parity: ``CIA(eta, barrier, strike, r, q)`` (.cpp:227-240).

        The European option has the payoff of the instrument, also for a put.
        """
        args = self._arguments
        assert args.payoff is not None
        assert args.exercise is not None
        eu_exercise = (
            args.exercise
            if isinstance(args.exercise, EuropeanExercise)
            else EuropeanExercise(args.exercise.last_date())
        )
        assert isinstance(args.payoff, PlainVanillaPayoff)
        eu_opt = VanillaOption(args.payoff, eu_exercise)
        eu_opt.set_pricing_engine(AnalyticEuropeanEngine(self._process))
        return eu_opt.npv() - self._CA(
            eta=eta, barrier=barrier, strike=strike, r=r, q=q
        )

    def _CoB1(
        self,
        *,
        barrier: float,
        strike: float,
        r: float,
        q: float,
    ) -> float:
        """Partial-Time-EndB1 closed form (DownOut / UpOut).

        # C++ parity: ``CoB1(barrier, strike, r, q)`` (.cpp:188-223).
        """
        b = r - q
        T = self._residual_time()
        S = self._underlying()
        mu_ = self._mu(strike=strike, b=b)
        g1_ = self._g1(barrier, strike, b)
        g2_ = self._g2(barrier, strike, b)
        g3_ = self._g3(barrier, strike, b)
        g4_ = self._g4(barrier, strike, b)
        e1_ = self._e1(barrier, strike, b)
        e2_ = self._e2(barrier, strike, b)
        e3_ = self._e3(barrier, strike, b)
        e4_ = self._e4(barrier, strike, b)
        rho_ = self._rho()
        HSMu = self._HS(S, barrier, 2 * mu_)
        HSMu1 = self._HS(S, barrier, 2 * (mu_ + 1))
        X1 = strike * ieee.exp(-r * T)

        if strike > barrier:
            result = S * ieee.exp((b - r) * T)
            result *= self._M(
                self._d1(strike, b), e1_, rho_
            ) - HSMu1 * self._M(self._f1(barrier, strike, b), -e3_, -rho_)
            result -= X1 * (
                self._M(self._d2(strike, b), e2_, rho_)
                - HSMu * self._M(self._f2(barrier, strike, b), -e4_, -rho_)
            )
            return result

        S1 = S * ieee.exp((b - r) * T)
        result = S1
        result *= self._M(-g1_, -e1_, rho_) - HSMu1 * self._M(
            -g3_, e3_, -rho_
        )
        result -= X1 * (
            self._M(-g2_, -e2_, rho_) - HSMu * self._M(-g4_, e4_, -rho_)
        )
        result -= S1 * (
            self._M(-self._d1(strike, b), -e1_, rho_)
            - HSMu1 * self._M(-self._f1(barrier, strike, b), e3_, -rho_)
        )
        result += X1 * (
            self._M(-self._d2(strike, b), -e2_, rho_)
            - HSMu * self._M(-self._f2(barrier, strike, b), e4_, -rho_)
        )
        result += S1 * (
            self._M(g1_, e1_, rho_) - HSMu1 * self._M(g3_, -e3_, -rho_)
        )
        result -= X1 * (
            self._M(g2_, e2_, rho_) - HSMu * self._M(g4_, -e4_, -rho_)
        )
        return result

    def _CoB2(
        self,
        *,
        barrier_type: BarrierType,
        barrier: float,
        strike: float,
        r: float,
        q: float,
    ) -> float:
        """Partial-Time-EndB2 closed form (DownOut / UpOut, strike<barrier).

        # C++ parity: ``CoB2(barrierType, barrier, strike, r, q)``
        # (.cpp:140-186). C++ QL_FAIL's if strike >= barrier.
        """
        b = r - q
        T = self._residual_time()
        S = self._underlying()
        mu_ = self._mu(strike=strike, b=b)
        g1_ = self._g1(barrier, strike, b)
        g2_ = self._g2(barrier, strike, b)
        g3_ = self._g3(barrier, strike, b)
        g4_ = self._g4(barrier, strike, b)
        e1_ = self._e1(barrier, strike, b)
        e2_ = self._e2(barrier, strike, b)
        e3_ = self._e3(barrier, strike, b)
        e4_ = self._e4(barrier, strike, b)
        rho_ = self._rho()
        HSMu = self._HS(S, barrier, 2 * mu_)
        HSMu1 = self._HS(S, barrier, 2 * (mu_ + 1))
        X1 = strike * ieee.exp(-r * T)

        if strike >= barrier:
            qassert.fail("case of strike>barrier is not implemented for OutEnd B2 type")

        if barrier_type == BarrierType.DownOut:
            result = S * ieee.exp((b - r) * T)
            result *= self._M(g1_, e1_, rho_) - HSMu1 * self._M(
                g3_, -e3_, -rho_
            )
            result -= X1 * (
                self._M(g2_, e2_, rho_) - HSMu * self._M(g4_, -e4_, -rho_)
            )
            return result

        if barrier_type == BarrierType.UpOut:
            result = S * ieee.exp((b - r) * T)
            result *= self._M(-g1_, -e1_, rho_) - HSMu1 * self._M(
                -g3_, e3_, -rho_
            )
            result -= X1 * (
                self._M(-g2_, -e2_, rho_) - HSMu * self._M(-g4_, e4_, -rho_)
            )
            result -= (
                S
                * ieee.exp((b - r) * T)
                * (
                    self._M(-self._d1(strike, b), -e1_, rho_)
                    - HSMu1
                    * self._M(e3_, -self._f1(barrier, strike, b), -rho_)
                )
            )
            result += X1 * (
                self._M(-self._d2(strike, b), -e2_, rho_)
                - HSMu * self._M(e4_, -self._f2(barrier, strike, b), -rho_)
            )
            return result

        qassert.fail("invalid barrier type")

    # ------------------------------------------------------------------
    # Helper functions (d_i, e_i, f_i, g_i, mu, rho, M)
    # ------------------------------------------------------------------

    def _underlying(self) -> float:
        return self._process.state_variable().value()

    def _residual_time(self) -> float:
        args = self._arguments
        assert args.exercise is not None
        return self._process.time(args.exercise.last_date())

    def _cover_event_time(self) -> float:
        args = self._arguments
        assert args.cover_event_date is not None
        return self._process.time(args.cover_event_date)

    def _volatility(self, t: float, strike: float) -> float:
        return self._process.black_volatility().black_vol_at_time(
            t, strike
        )

    def _zero_rate(self, curve: YieldTermStructure) -> float:
        """# C++ parity: ``zeroRate(residualTime(), Continuous, NoFrequency)`` (.cpp:39-42)."""
        return curve.zero_rate(
            self._residual_time(),
            compounding=Compounding.Continuous,
            frequency=Frequency.NoFrequency,
        ).rate()

    def _mu(self, *, strike: float, b: float) -> float:
        """# C++ parity: ``mu(strike, b)`` (.cpp:304-307)."""
        vol = self._volatility(self._cover_event_time(), strike)
        return ieee.divide(b - (vol * vol) / 2.0, vol * vol)

    def _rho(self) -> float:
        """# C++ parity: ``rho()`` (.cpp:300-302)."""
        return ieee.sqrt(self._cover_event_time() / self._residual_time())

    def _M(self, a: float, b: float, rho: float) -> float:
        """Bivariate cumulative normal at (a, b) with correlation rho.

        # C++ parity: ``M(a, b, rho)`` (.cpp:295-298).
        """
        return BivariateCumulativeNormalDistributionDr78(rho)(a, b)

    def _d1(self, strike: float, b: float) -> float:
        """# C++ parity: ``d1(strike, b)`` (.cpp:309-313)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return ieee.divide(ieee.log(self._underlying() / strike) + (b + vol * vol / 2.0) * T2, ieee.sqrt(T2) * vol)

    def _d2(self, strike: float, b: float) -> float:
        """# C++ parity: ``d2(strike, b)`` (.cpp:315-319)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return self._d1(strike, b) - vol * ieee.sqrt(T2)

    def _e1(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``e1(barrier, strike, b)`` (.cpp:321-325)."""
        T1 = self._cover_event_time()
        vol = self._volatility(T1, strike)
        return ieee.divide(ieee.log(ieee.divide(self._underlying(), barrier))
            + (b + vol * vol / 2.0) * T1, ieee.sqrt(T1) * vol)

    def _e2(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``e2(barrier, strike, b)`` (.cpp:327-331)."""
        T1 = self._cover_event_time()
        vol = self._volatility(T1, strike)
        return self._e1(barrier, strike, b) - vol * ieee.sqrt(T1)

    def _e3(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``e3(barrier, strike, b)`` (.cpp:333-337)."""
        T1 = self._cover_event_time()
        vol = self._volatility(T1, strike)
        return self._e1(barrier, strike, b) + (
            ieee.divide(2.0 * ieee.log(barrier / self._underlying()), vol * ieee.sqrt(T1))
        )

    def _e4(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``e4(barrier, strike, b)`` (.cpp:339-342)."""
        t = self._cover_event_time()
        return self._e3(barrier, strike, b) - self._volatility(
            t, strike
        ) * ieee.sqrt(t)

    def _g1(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``g1(barrier, strike, b)`` (.cpp:344-348)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return ieee.divide(ieee.log(ieee.divide(self._underlying(), barrier))
            + (b + vol * vol / 2.0) * T2, ieee.sqrt(T2) * vol)

    def _g2(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``g2(barrier, strike, b)`` (.cpp:350-354)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return self._g1(barrier, strike, b) - vol * ieee.sqrt(T2)

    def _g3(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``g3(barrier, strike, b)`` (.cpp:356-360)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return self._g1(barrier, strike, b) + (
            ieee.divide(2.0 * ieee.log(barrier / self._underlying()), vol * ieee.sqrt(T2))
        )

    def _g4(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``g4(barrier, strike, b)`` (.cpp:362-366)."""
        T2 = self._residual_time()
        vol = self._volatility(T2, strike)
        return self._g3(barrier, strike, b) - vol * ieee.sqrt(T2)

    def _f1(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``f1(barrier, strike, b)`` (.cpp:282-288)."""
        S = self._underlying()
        T = self._residual_time()
        sigma = self._volatility(T, strike)
        return ieee.divide(ieee.log(S / strike)
            + 2 * ieee.log(barrier / S)
            + (b + (sigma * sigma / 2.0)) * T, sigma * ieee.sqrt(T))

    def _f2(self, barrier: float, strike: float, b: float) -> float:
        """# C++ parity: ``f2(barrier, strike, b)`` (.cpp:290-293)."""
        T = self._residual_time()
        return self._f1(barrier, strike, b) - self._volatility(
            T, strike
        ) * ieee.sqrt(T)

    @staticmethod
    def _HS(S: float, H: float, power: float) -> float:
        """# C++ parity: ``HS(S, H, power) = pow(H/S, power)`` (.cpp:368-370)."""
        return ieee.power(H / S, power)


def _flip_barrier_type(bt: BarrierType | None) -> BarrierType:
    """# C++ parity: ``getSymmetricBarrierType`` lambda (.cpp:111-116), which takes no type for a down-and-out barrier."""
    if bt == BarrierType.UpIn:
        return BarrierType.DownIn
    if bt == BarrierType.DownIn:
        return BarrierType.UpIn
    if bt == BarrierType.UpOut:
        return BarrierType.DownOut
    return BarrierType.UpOut


__all__ = ["AnalyticPartialTimeBarrierOptionEngine"]
