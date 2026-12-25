"""CapFloorTermVolCurve — at-the-money cap/floor volatilities by option tenor.

# C++ parity: ql/termstructures/volatility/capfloor/capfloortermvolcurve.{hpp,cpp}
# (v1.43).

The curve goes through the pillars with a natural cubic spline over time and extends it past them; the strike is
ignored. C++ has no choice of interpolation: the ``interpolator`` argument is an extension of this port.

The volatilities are numbers or quotes. The curve follows the quotes and, when built with settlement days, the
evaluation date.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.interpolations.cubic_interpolation import CubicNaturalSpline
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_volatility_structure import (
    CapFloorTermVolatilityStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import ordinal


class CapFloorTermVolCurve(CapFloorTermVolatilityStructure, LazyObject):
    """Cap/floor at-the-money term volatility curve."""

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention,
        option_tenors: Sequence[Period],
        vols: Sequence[float | Quote],
        calendar: Calendar,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
        interpolator: Callable[[Array, Array], Interpolation] = CubicNaturalSpline,
    ) -> None:
        CapFloorTermVolatilityStructure.__init__(
            self,
            business_day_convention=business_day_convention,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter if day_counter is not None else Actual365Fixed(),
            settlement_days=settlement_days,
        )
        LazyObject.__init__(self)
        self._option_tenors: list[Period] = list(option_tenors)
        self._vol_quotes: list[Quote] = [v if isinstance(v, Quote) else SimpleQuote(float(v)) for v in vols]
        self._interpolator: Callable[[Array, Array], Interpolation] = interpolator
        self._evaluation_date: Date | None = None
        self._option_dates: list[Date] = []
        self._option_times: list[float] = []

        self._check_inputs()
        self._initialize_option_dates_and_times()
        for quote in self._vol_quotes:
            quote.register_with(self)
        # The quotes are not read before they are needed
        self._interpolation: Interpolation = self._interpolate([0.0] * len(self._vol_quotes))

    def _check_inputs(self) -> None:
        # # C++ parity: checkInputs (capfloortermvolcurve.cpp:123-138).
        tenors = self._option_tenors
        qassert.require(len(tenors) > 0, "empty option tenor vector")
        qassert.require(
            len(tenors) == len(self._vol_quotes),
            f"mismatch between number of option tenors ({len(tenors)}) and number of volatilities "
            f"({len(self._vol_quotes)})",
        )
        qassert.require(tenors[0] > Period(0, TimeUnit.Days), f"negative first option tenor: {tenors[0]}")
        for i in range(1, len(tenors)):
            qassert.require(
                tenors[i] > tenors[i - 1],
                f"non increasing option tenor: {ordinal(i)} is {tenors[i - 1]}, {ordinal(i + 1)} is {tenors[i]}",
            )

    def _initialize_option_dates_and_times(self) -> None:
        self._option_dates = [self.option_date_from_tenor(p) for p in self._option_tenors]
        self._option_times = [self.time_from_reference(d) for d in self._option_dates]

    def _interpolate(self, vols: Sequence[float]) -> Interpolation:
        return self._interpolator(
            np.asarray(self._option_times, dtype=np.float64), np.asarray(vols, dtype=np.float64)
        )

    # --- LazyObject interface --------------------------------------------

    def update(self) -> None:
        """# C++ parity: ``update`` (capfloortermvolcurve.cpp:157-169)."""
        if self._moving:
            d = ObservableSettings().evaluation_date_or_today()
            if self._evaluation_date != d:
                self._evaluation_date = d
                # As in C++ the old reference date is still in place here, so the pillars lag one change behind
                self._initialize_option_dates_and_times()
        CapFloorTermVolatilityStructure.update(self)
        LazyObject.update(self)

    def _perform_calculations(self) -> None:
        self._interpolation = self._interpolate([q.value() for q in self._vol_quotes])

    # --- inspectors ------------------------------------------------------

    def option_tenors(self) -> list[Period]:
        return list(self._option_tenors)

    def option_dates(self) -> list[Date]:
        self.calculate()
        return list(self._option_dates)

    def option_times(self) -> list[float]:
        self.calculate()
        return list(self._option_times)

    # --- TermStructure interface -----------------------------------------

    def max_date(self) -> Date:
        self.calculate()
        return self.option_date_from_tenor(self._option_tenors[-1])

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def _volatility_impl(self, t: float, strike: float) -> float:
        _ = strike  # ATM-only
        self.calculate()
        return self._interpolation(t, allow_extrapolation=True)
