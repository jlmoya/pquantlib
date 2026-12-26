"""OptionletStripper2 — strip ATM caplet vols from a CapFloorTermVolCurve.

# C++ parity: ql/termstructures/volatility/optionlet/optionletstripper2.{hpp,cpp}
# (v1.44.1).

Extends a pre-stripped :class:`OptionletStripper1` (which gives a
strike grid + per-fixing vols across that grid) by *augmenting* each
caplet row with one extra column — the **ATM strike** for each
option-expiry on the supplied :class:`CapFloorTermVolCurve` — populated
with the ATM caplet vol that, when overlaid as an additive spread on
the stripper1 surface, reproduces the cap NPV implied by the curve.

The Brent root-find solves, for each option-expiry j:

  cap_npv(stripper1.vols + spread_j) = cap_npv(atm_cap_vol_j)

Like C++, this class derives from
:class:`~pquantlib.termstructures.volatility.optionlet.optionlet_stripper.OptionletStripper`
and re-builds its base from stripper1's own surface / index / vol type /
displacement / optionlet frequency / payment lag (optionletstripper2.cpp:40-46), so its
tenor grid is independently recomputed rather than delegated. Only
``_perform_calculations`` — which copies stripper1's date grid and then
augments the strike/vol rows — lives here.
"""

from __future__ import annotations

from bisect import bisect_left

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.instruments.cap_floor import CapFloor, CapFloorType
from pquantlib.math.closeness import close
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import (
    CapFloorTermVolCurve,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper import (
    OptionletStripper,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import (
    OptionletStripper1,
)
from pquantlib.termstructures.volatility.optionlet.spreaded_optionlet_vol import (
    SpreadedOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import (
    StrippedOptionletAdapter,
)

# # C++ parity: optionletstripper2.hpp:71-72, optionletstripper2.cpp:152.
_MAX_EVALUATIONS: int = 10000
_ACCURACY: float = 1.0e-6
_MAX_SPREAD: float = 0.1


class OptionletStripper2(OptionletStripper):
    """Augment OptionletStripper1 with ATM caplet vols from a term-vol curve."""

    def __init__(
        self,
        *,
        optionlet_stripper_1: OptionletStripper1,
        atm_cap_floor_term_vol_curve: CapFloorTermVolCurve,
    ) -> None:
        # # C++ parity: OptionletStripper2::OptionletStripper2
        # (optionletstripper2.cpp:37-57) — the base is re-built from
        # stripper1's own inputs, with an EMPTY discount handle, so the tenor
        # walk is recomputed rather than delegated.
        super().__init__(
            optionlet_stripper_1.term_vol_surface(),
            optionlet_stripper_1.ibor_index(),
            None,
            optionlet_stripper_1.volatility_type(),
            optionlet_stripper_1.displacement(),
            optionlet_stripper_1.optionlet_frequency(),
            optionlet_stripper_1.payment_lag(),
        )
        self._s1: OptionletStripper1 = optionlet_stripper_1
        self._curve: CapFloorTermVolCurve = atm_cap_floor_term_vol_curve
        # # C++ parity: ``dc_(stripper1_->termVolSurface()->dayCounter())``
        # (optionletstripper2.cpp:48).
        self._dc = optionlet_stripper_1.term_vol_surface().day_counter()

        # # C++ parity: optionletstripper2.cpp:55-56.
        qassert.require(
            self._dc == self._curve.day_counter(),
            "different day counters provided",
        )

        optionlet_stripper_1.register_with(self)
        atm_cap_floor_term_vol_curve.register_with(self)

        self._n_expiries: int = len(self._curve.option_tenors())

        # State populated by _perform_calculations.
        self._atm_strikes: list[float] = [0.0] * self._n_expiries
        self._atm_prices: list[float] = [0.0] * self._n_expiries
        self._spreads_vol: list[float] = [0.0] * self._n_expiries

    # --- public diagnostics ----------------------------------------------

    def atm_cap_floor_strikes(self) -> list[float]:
        """# C++ parity: optionletstripper2.cpp:217-220."""
        self.calculate()
        return list(self._atm_strikes)

    def atm_cap_floor_prices(self) -> list[float]:
        """# C++ parity: optionletstripper2.cpp:222-225."""
        self.calculate()
        return list(self._atm_prices)

    def spreads_vol(self) -> list[float]:
        """# C++ parity: optionletstripper2.cpp:212-215."""
        self.calculate()
        return list(self._spreads_vol)

    # --- internal -------------------------------------------------------
    #
    # The whole StrippedOptionletBase read interface is inherited from
    # OptionletStripper — # C++ parity: optionletstripper.cpp:109-201. C++
    # OptionletStripper2 overrides NONE of it; the values arrive by copying
    # stripper1's grid into the base's own vectors below.

    def _perform_calculations(self) -> None:
        """Imply one spread per expiry and add an at-the-money column to the rows it covers.

        # C++ parity: OptionletStripper2::performCalculations (optionletstripper2.cpp:59-145).
        """
        # # C++ parity: optionletstripper2.cpp:61-70 — copy stripper1's date
        # grid into THIS object's base vectors. Reading any of stripper1's
        # accessors forces its own calculate() first, exactly as in C++.
        self._optionlet_dates = self._s1.optionlet_fixing_dates()
        self._optionlet_payment_dates = self._s1.optionlet_payment_dates()
        self._optionlet_accrual_periods = self._s1.optionlet_accrual_periods()
        self._optionlet_times = self._s1.optionlet_fixing_times()
        self._atm_optionlet_rate = self._s1.atm_optionlet_rates()
        for i in range(len(self._optionlet_times)):
            self._optionlet_strikes[i] = self._s1.optionlet_strikes(i)
            self._optionlet_volatilities[i] = self._s1.optionlet_volatilities(i)

        curve = self._discount_handle()
        n_optionlets = len(self._optionlet_volatilities)
        caps: list[CapFloor] = []
        # how many of the first optionlets each cap adjusts
        counts: list[int] = []
        for j, (tenor, time) in enumerate(
            zip(self._curve.option_tenors(), self._curve.option_times(), strict=True)
        ):
            atm_vol = self._curve.volatility(time, 33.3333)  # dummy strike
            leg = self._make_cap_floor_leg(tenor)
            if self._is_overnight_index():
                qassert.require(
                    len(leg) <= n_optionlets,
                    f"ATM cap/floor for expiry {tenor} extends beyond the source optionlet surface",
                )
            count = min(len(leg), n_optionlets)
            if _coupon(leg[0]).fixing_date() < self._optionlet_dates[0]:
                # its volatility is extrapolated from the first two optionlets
                qassert.require(
                    n_optionlets >= 2,
                    "cannot extrapolate an ATM cap/floor fixing before the "
                    "first optionlet date from fewer than two optionlet nodes",
                )
                count = max(count, 2)
            counts.append(count)
            self._atm_strikes[j] = CashFlows.atm_rate(leg, curve, False, curve.reference_date())
            cap = CapFloor.from_strikes(CapFloorType.Cap, leg, [self._atm_strikes[j]])
            cap.set_pricing_engine(self._make_cap_floor_pricing_engine(curve, SimpleQuote(atm_vol)))
            caps.append(cap)
            self._atm_prices[j] = cap.npv()

        adapter = StrippedOptionletAdapter(self._s1)
        adapter.enable_extrapolation(True)
        self._spreads_vol = [
            self._implied_spread(j, cap, adapter) for j, cap in enumerate(caps)
        ]

        for count, atm_strike, spread in zip(
            counts, self._atm_strikes, self._spreads_vol, strict=True
        ):
            for i in range(count):
                unadjusted = adapter.volatility(self._optionlet_times[i], atm_strike)
                at = bisect_left(self._optionlet_strikes[i], atm_strike)
                self._optionlet_strikes[i].insert(at, atm_strike)
                self._optionlet_volatilities[i].insert(at, unadjusted + spread)

    def _implied_spread(self, j: int, cap: CapFloor, adapter: StrippedOptionletAdapter) -> float:
        """Spread over the stripped volatilities at which ``cap`` is worth its price at the money.

        A negative spread stops where the lowest volatility of the coupons becomes zero.

        # C++ parity: ``spreadsVolImplied`` (optionletstripper2.cpp:147-210).
        """
        tenor, strike, target = self._curve.option_tenors()[j], self._atm_strikes[j], self._atm_prices[j]
        min_base_vol = min(
            adapter.volatility(_coupon(cf).fixing_date(), strike, True) for cf in cap.floating_leg()
        )
        qassert.require(
            min_base_vol >= 0.0, f"negative optionlet volatility at ATM strike {strike:g}"
        )

        spread_quote = SimpleQuote(-1.0)
        cap.set_pricing_engine(
            self._make_cap_floor_pricing_engine(
                self._discount_handle(), SpreadedOptionletVolatility(adapter, spread_quote)
            )
        )

        def objective(spread: float) -> float:
            spread_quote.set_value(spread)
            return cap.npv() - target

        solver = Brent()
        solver.set_max_evaluations(_MAX_EVALUATIONS)
        value = objective(0.0)
        if close(value, 0.0):
            return 0.0
        price = f"ATM cap/floor price for option expiry {tenor}"
        if value > 0.0:
            min_spread = -min_base_vol
            qassert.require(
                min_base_vol > 0.0 and objective(min_spread) <= 0.0,
                f"{price} is below the minimum attainable price",
            )
            return solver.solve(objective, _ACCURACY, 0.5 * min_spread, min_spread, 0.0)
        qassert.require(
            objective(_MAX_SPREAD) >= 0.0,
            f"{price} requires a volatility spread greater than {_MAX_SPREAD:g}",
        )
        return solver.solve(objective, _ACCURACY, 0.5 * _MAX_SPREAD, 0.0, _MAX_SPREAD)


def _coupon(cash_flow: CashFlow) -> FloatingRateCoupon:
    assert isinstance(cash_flow, FloatingRateCoupon)
    return cash_flow


__all__ = ["OptionletStripper2"]
