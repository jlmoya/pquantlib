"""CapFloorTermVolSurface — cap/floor volatilities by option tenor and strike.

# C++ parity: ql/termstructures/volatility/capfloor/capfloortermvolsurface.{hpp,cpp}
# (v1.43).

The surface goes through the pillars with a bicubic spline and extends it past them, also below the first tenor. C++
has no choice of interpolation: the ``interpolator`` argument is an extension of this port.

The volatilities are numbers or quotes. The surface follows the quotes and, when built with settlement days, the
evaluation date.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.array import Array
from pquantlib.math.interpolations.bicubic_spline import BicubicSpline
from pquantlib.math.matrix import Matrix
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
from pquantlib.utilities.data_formatters import ordinal, rate

# Structural type for a 2-D interpolator: ``(xs, ys, z) -> callable
# accepting (x, y[, *, allow_extrapolation])`` returning a float.
# Matches both ``BilinearInterpolation`` (concrete) and
# ``BicubicSpline`` (which inherits ``Interpolation2D``).
_Interp2DFactory = Callable[[Array, Array, Matrix], Callable[..., float]]


class CapFloorTermVolSurface(CapFloorTermVolatilityStructure, LazyObject):
    """Cap/floor smile volatility surface — 2-D interpolation in (t, K)."""

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention,
        option_tenors: Sequence[Period],
        strikes: Sequence[float],
        volatilities: Matrix | Sequence[Sequence[float | Quote]],
        calendar: Calendar,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
        interpolator: _Interp2DFactory = BicubicSpline,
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
        self._strikes: list[float] = [float(s) for s in strikes]
        rows: Iterable[Iterable[float | Quote]] = volatilities
        self._vol_quotes: list[list[Quote]] = [
            [v if isinstance(v, Quote) else SimpleQuote(float(v)) for v in row] for row in rows
        ]
        self._interpolator: _Interp2DFactory = interpolator
        self._evaluation_date: Date | None = None
        self._option_dates: list[Date] = []
        self._option_times: list[float] = []
        self._interpolation: Callable[..., float]

        self._check_inputs()
        self._initialize_option_dates_and_times()
        for i, row in enumerate(self._vol_quotes):
            qassert.require(
                len(row) == len(self._strikes),
                f"{ordinal(i + 1)} row of vol handles has size {len(row)} instead of {len(self._strikes)}",
            )
        for row in self._vol_quotes:
            for quote in row:
                quote.register_with(self)
        self._perform_calculations()

    def _check_inputs(self) -> None:
        # # C++ parity: checkInputs (capfloortermvolsurface.cpp:150-176).
        tenors, strikes = self._option_tenors, self._strikes
        qassert.require(len(tenors) > 0, "empty option tenor vector")
        qassert.require(
            len(tenors) == len(self._vol_quotes),
            f"mismatch between number of option tenors ({len(tenors)}) and number of volatility rows "
            f"({len(self._vol_quotes)})",
        )
        qassert.require(tenors[0] > Period(0, TimeUnit.Days), f"negative first option tenor: {tenors[0]}")
        for i in range(1, len(tenors)):
            qassert.require(
                tenors[i] > tenors[i - 1],
                f"non increasing option tenor: {ordinal(i)} is {tenors[i - 1]}, {ordinal(i + 1)} is {tenors[i]}",
            )
        columns = len(self._vol_quotes[0])
        qassert.require(
            len(strikes) == columns, f"mismatch between strikes({len(strikes)}) and vol columns ({columns})"
        )
        for j in range(1, len(strikes)):
            qassert.require(
                strikes[j - 1] < strikes[j],
                f"non increasing strikes: {ordinal(j)} is {rate(strikes[j - 1])}, "
                f"{ordinal(j + 1)} is {rate(strikes[j])}",
            )

    def _initialize_option_dates_and_times(self) -> None:
        self._option_dates = [self.option_date_from_tenor(p) for p in self._option_tenors]
        self._option_times = [self.time_from_reference(d) for d in self._option_dates]

    # --- LazyObject interface --------------------------------------------

    def update(self) -> None:
        """# C++ parity: ``update`` (capfloortermvolsurface.cpp:195-207)."""
        if self._moving:
            d = ObservableSettings().evaluation_date_or_today()
            if self._evaluation_date != d:
                self._evaluation_date = d
                # As in C++ the old reference date is still in place here, so the pillars lag one change behind
                self._initialize_option_dates_and_times()
        CapFloorTermVolatilityStructure.update(self)
        LazyObject.update(self)

    def _perform_calculations(self) -> None:
        # The interpolators expect z[y, x] with y = time (rows) and x = strike (columns).
        self._interpolation = self._interpolator(
            np.asarray(self._strikes, dtype=np.float64),
            np.asarray(self._option_times, dtype=np.float64),
            np.asarray([[q.value() for q in row] for row in self._vol_quotes], dtype=np.float64),
        )

    # --- inspectors ------------------------------------------------------

    def option_tenors(self) -> list[Period]:
        return list(self._option_tenors)

    def option_dates(self) -> list[Date]:
        self.calculate()
        return list(self._option_dates)

    def option_times(self) -> list[float]:
        self.calculate()
        return list(self._option_times)

    def strikes(self) -> list[float]:
        return list(self._strikes)

    # --- TermStructure interface -----------------------------------------

    def max_date(self) -> Date:
        self.calculate()
        return self.option_date_from_tenor(self._option_tenors[-1])

    def min_strike(self) -> float:
        return self._strikes[0]

    def max_strike(self) -> float:
        return self._strikes[-1]

    def _volatility_impl(self, t: float, strike: float) -> float:
        self.calculate()
        return self._interpolation(strike, t, allow_extrapolation=True)
