"""BlackVolTermStructure view of an Andreasen-Huge interpolation.

# C++ parity: ql/termstructures/volatility/equityfx/andreasenhugevolatilityadapter.hpp +
#             andreasenhugevolatilityadapter.cpp (v1.44.1).

:class:`AndreasenHugeVolatilityInterpl` produces *prices*; anything expecting a
``BlackVolTermStructure`` wants *variances*. This adapter closes the gap the
only way that is model-free: it asks the interpolation for the out-of-the-money
option price at ``(t, strike)`` — put below the forward, call above, so vega is
largest and the root is best conditioned — and inverts the Black formula.

All the term-structure metadata (calendar, day counter, settlement days,
reference date) is delegated to the interpolation's risk-free curve, exactly as
C++ does. When that curve was built on an explicit reference date its calendar
is empty and its settlement days are unset, so those two accessors *throw* —
that pass-through is the documented behaviour, not a gap in this class.
"""

from __future__ import annotations

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev_li_rs
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_interpl import (
    AndreasenHugeVolatilityInterpl,
)
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVarianceTermStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class AndreasenHugeVolatilityAdapter(BlackVarianceTermStructure):
    """``BlackVarianceTermStructure`` over an Andreasen-Huge interpolation.

    # C++ parity: ``class AndreasenHugeVolatilityAdapter``
    # (andreasenhugevolatilityadapter.hpp:33).

    Args:
        vol_interpl: the calibrated interpolation to read prices from.
        eps: accuracy handed to the LiRS inversion (C++ default 1e-6).
    """

    def __init__(
        self, vol_interpl: AndreasenHugeVolatilityInterpl, eps: float = 1e-6
    ) -> None:
        # C++ default-constructs its base, i.e. the delegated mode: no stored
        # reference date, calendar or day counter — every accessor is
        # overridden below to read the risk-free curve instead.
        super().__init__(business_day_convention=BusinessDayConvention.Following)
        self._eps: float = eps
        self._vol_interpl: AndreasenHugeVolatilityInterpl = vol_interpl

    # --- TermStructure interface, all delegated ----------------------------

    def max_date(self) -> Date:
        """# C++ parity: andreasenhugevolatilityadapter.cpp:48-50."""
        return self._vol_interpl.max_date()

    def min_strike(self) -> float:
        """# C++ parity: cpp:51-53."""
        return self._vol_interpl.min_strike()

    def max_strike(self) -> float:
        """# C++ parity: cpp:54-56."""
        return self._vol_interpl.max_strike()

    def calendar(self) -> Calendar:
        """# C++ parity: cpp:57-59 — the risk-free curve's calendar.

        Throws when that curve has none, exactly as C++ does.
        """
        return self._vol_interpl.risk_free_rate().calendar()

    def day_counter(self) -> DayCounter:
        """# C++ parity: cpp:60-62."""
        return self._vol_interpl.risk_free_rate().day_counter()

    def settlement_days(self) -> int:
        """# C++ parity: cpp:66-68.

        Throws when the risk-free curve was built on an explicit reference
        date, exactly as C++ does.
        """
        return self._vol_interpl.risk_free_rate().settlement_days()

    def reference_date(self) -> Date:
        """# C++ parity: cpp:63-65."""
        return self._vol_interpl.risk_free_rate().reference_date()

    def atm_level(self, t: float) -> float:
        """# C++ parity: cpp:69-71 — the forward."""
        return self._vol_interpl.fwd(t)

    # --- BlackVarianceTermStructure hook -----------------------------------

    def _black_variance_impl(self, t: float, strike: float) -> float:
        """# C++ parity: ``blackVarianceImpl`` (cpp:33-45).

        The out-of-the-money side is chosen per query, then the Black formula
        is inverted with the LiRS iteration (1000 iterations, accuracy
        ``eps``) and the resulting std-dev squared.
        """
        fwd = self._vol_interpl.fwd(t)
        option_type = OptionType.Put if fwd > strike else OptionType.Call
        npv = self._vol_interpl.option_price(t, strike, option_type)
        std_dev = black_formula_implied_std_dev_li_rs(
            option_type,
            strike,
            fwd,
            npv,
            self._vol_interpl.risk_free_rate().discount(t),
            0.0,
            None,
            1.0,
            self._eps,
            1000,
        )
        return std_dev * std_dev


__all__ = ["AndreasenHugeVolatilityAdapter"]
