"""OptionletStripper2 — strip ATM caplet vols from a CapFloorTermVolCurve.

# C++ parity: ql/termstructures/volatility/optionlet/optionletstripper2.{hpp,cpp}
# (v1.43).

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
displacement / optionlet frequency (optionletstripper2.cpp:39-44), so its
tenor grid is independently recomputed rather than delegated. Only
``_perform_calculations`` — which copies stripper1's date grid and then
augments the strike/vol rows — lives here.

As in C++ the caps are always priced with ``BlackCapFloorEngine``, without the
displacement of stripper1 on the at-the-money side. Normal volatilities are
refused by that engine, and on shifted ones the spread also absorbs the shift.
"""

from __future__ import annotations

from bisect import bisect_left

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.instruments.cap_floor import CapFloor, CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.pricingengines.capfloor.black_capfloor_engine import BlackCapFloorEngine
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

# # C++ parity: optionletstripper2.hpp:75-76, optionletstripper2.cpp:127.
_MAX_EVALUATIONS: int = 10000
_ACCURACY: float = 1.0e-6
_INIT_GUESS: float = 0.0001
_MIN_SPREAD: float = -0.1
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
        # (optionletstripper2.cpp:36-55) — the base is re-built from
        # stripper1's own inputs, with an EMPTY discount handle, so the tenor
        # walk is recomputed rather than delegated.
        super().__init__(
            optionlet_stripper_1.term_vol_surface(),
            optionlet_stripper_1.ibor_index(),
            None,
            optionlet_stripper_1.volatility_type(),
            optionlet_stripper_1.displacement(),
            optionlet_stripper_1.optionlet_frequency(),
        )
        self._s1: OptionletStripper1 = optionlet_stripper_1
        self._curve: CapFloorTermVolCurve = atm_cap_floor_term_vol_curve
        # # C++ parity: ``dc_(stripper1_->termVolSurface()->dayCounter())``
        # (optionletstripper2.cpp:46).
        self._dc = optionlet_stripper_1.term_vol_surface().day_counter()

        # # C++ parity: optionletstripper2.cpp:53-54.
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
        """# C++ parity: optionletstripper2.cpp:143-146."""
        self.calculate()
        return list(self._atm_strikes)

    def atm_cap_floor_prices(self) -> list[float]:
        """# C++ parity: optionletstripper2.cpp:148-151."""
        self.calculate()
        return list(self._atm_prices)

    def spreads_vol(self) -> list[float]:
        """# C++ parity: optionletstripper2.cpp:138-141."""
        self.calculate()
        return list(self._spreads_vol)

    # --- internal -------------------------------------------------------
    #
    # The whole StrippedOptionletBase read interface is inherited from
    # OptionletStripper — # C++ parity: optionletstripper.cpp:87-175. C++
    # OptionletStripper2 overrides NONE of it; the values arrive by copying
    # stripper1's grid into the base's own vectors below.

    def _perform_calculations(self) -> None:
        """Imply one spread per expiry and add an at-the-money column to the rows it covers.

        # C++ parity: OptionletStripper2::performCalculations (optionletstripper2.cpp:58-121).
        """
        # # C++ parity: optionletstripper2.cpp:60-68 — copy stripper1's date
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

        ibor_index = self.ibor_index()
        curve = self._discount_handle()
        caps: list[CapFloor] = []
        for j, (tenor, time) in enumerate(
            zip(self._curve.option_tenors(), self._curve.option_times(), strict=True)
        ):
            atm_vol = self._curve.volatility(time, 33.3333)  # dummy strike
            cap = (
                MakeCapFloor(CapFloorType.Cap, tenor, ibor_index)
                .with_pricing_engine(BlackCapFloorEngine(curve, atm_vol, self._dc))
                .build()
            )
            caps.append(cap)
            self._atm_strikes[j] = CashFlows.atm_rate(
                cap.floating_leg(), curve, False, curve.reference_date()
            )
            self._atm_prices[j] = cap.npv()

        adapter = StrippedOptionletAdapter(self._s1)
        adapter.enable_extrapolation(True)
        self._spreads_vol = [
            self._implied_spread(cap, price, adapter)
            for cap, price in zip(caps, self._atm_prices, strict=True)
        ]

        for cap, atm_strike, spread in zip(
            caps, self._atm_strikes, self._spreads_vol, strict=True
        ):
            # C++ stops at ``i <= size``, one row past the last optionlet of the cap.
            n_rows = min(len(cap.floating_leg()) + 1, len(self._optionlet_volatilities))
            for i in range(n_rows):
                unadjusted = adapter.volatility(self._optionlet_times[i], atm_strike)
                at = bisect_left(self._optionlet_strikes[i], atm_strike)
                self._optionlet_strikes[i].insert(at, atm_strike)
                self._optionlet_volatilities[i].insert(at, unadjusted + spread)

    def _implied_spread(
        self, cap: CapFloor, target: float, adapter: StrippedOptionletAdapter
    ) -> float:
        """Spread over the stripped volatilities at which ``cap`` is worth ``target``.

        # C++ parity: optionletstripper2.cpp:123-136 and ObjectiveFunction (…2.cpp:157-188).
        """
        spread_quote = SimpleQuote(-1.0)
        cap.set_pricing_engine(
            BlackCapFloorEngine(
                self._discount_handle(), SpreadedOptionletVolatility(adapter, spread_quote)
            )
        )

        def objective(spread: float) -> float:
            spread_quote.set_value(spread)
            return cap.npv() - target

        solver = Brent()
        solver.set_max_evaluations(_MAX_EVALUATIONS)
        return solver.solve(objective, _ACCURACY, _INIT_GUESS, _MIN_SPREAD, _MAX_SPREAD)


__all__ = ["OptionletStripper2"]
