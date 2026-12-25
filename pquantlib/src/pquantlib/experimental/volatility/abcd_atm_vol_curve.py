"""AbcdAtmVolCurve — Abcd-interpolated ATM (no-smile) IR vol curve.

# C++ parity: ql/experimental/volatility/abcdatmvolcurve.{hpp,cpp} (v1.43).

Concrete :class:`BlackAtmVolCurve` whose ATM volatilities are fitted by the
Rebonato (a, b, c, d) form. The fit may exclude selected option tenors
(``inclusion_in_interpolation``) while still exposing their dates and times.

The ATM vol at time ``t`` is ``k(t) * abcd(t)``, where ``abcd(t)`` is the fitted
Black volatility and ``k`` is linear between the factors that make the fit match
the input at the included tenors. There is no volatility outside those tenors.

The first fit happens in the constructor. The first use, and each first use after
a change, fits again from the last result, so the numbers depend on the history of
the curve. The inspectors of the fit do not start one.

The quotes are held directly rather than through handles.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.experimental.volatility.black_atm_vol_curve import BlackAtmVolCurve
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.interpolations.abcd_interpolation import AbcdInterpolation
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.visitor import Visitor
from pquantlib.quotes.quote import Quote
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.utilities.data_formatters import ordinal


class AbcdAtmVolCurve(BlackAtmVolCurve):
    """Abcd-parametric ATM (no-smile) interest-rate volatility curve."""

    def __init__(
        self,
        settlement_days: int,
        calendar: Calendar,
        option_tenors: Sequence[Period],
        vol_handles: Sequence[Quote],
        inclusion_in_interpolation: Sequence[bool] | None = None,
        business_day_convention: BusinessDayConvention = BusinessDayConvention.Following,
        day_counter: DayCounter | None = None,
    ) -> None:
        dc = day_counter if day_counter is not None else Actual365Fixed()
        super().__init__(
            business_day_convention=business_day_convention,
            calendar=calendar,
            day_counter=dc,
            settlement_days=settlement_days,
        )
        self._n_option_tenors: int = len(option_tenors)
        self._option_tenors: list[Period] = list(option_tenors)
        self._vol_handles: list[Quote] = list(vol_handles)
        flags = (
            [True] if inclusion_in_interpolation is None
            else list(inclusion_in_interpolation)
        )
        self._inclusion: list[bool] = flags

        self._check_inputs()
        self._calculated: bool = False
        self._evaluation_date: Date | None = None
        self._option_dates: list[Date] = []
        self._option_times: list[float] = []
        self._actual_option_tenors: list[Period] = []
        # the interpolation reads these two arrays, which are filled in place
        self._actual_option_times: Array = np.zeros(self._inclusion.count(True))
        self._actual_vols: Array = np.zeros(self._inclusion.count(True))
        self._initialize_option_dates_and_times()
        self._read_volatilities()
        self._interpolation: AbcdInterpolation = AbcdInterpolation(self._actual_option_times, self._actual_vols)
        # Register with each quote so the curve refreshes on changes.
        for q in self._vol_handles:
            q.register_with(self)

    # --- input validation --------------------------------------------------

    def _check_inputs(self) -> None:
        qassert.require(self._n_option_tenors > 0, "empty option tenor vector")
        qassert.require(
            self._n_option_tenors == len(self._vol_handles),
            f"mismatch between number of option tenors ({self._n_option_tenors}) "
            f"and number of volatilities ({len(self._vol_handles)})",
        )
        zero = Period(0, self._option_tenors[0].units)
        qassert.require(
            self._option_tenors[0] > zero,
            f"negative first option tenor: {self._option_tenors[0]}",
        )
        for i in range(1, self._n_option_tenors):
            qassert.require(
                self._option_tenors[i] > self._option_tenors[i - 1],
                f"non increasing option tenor: {ordinal(i)} is {self._option_tenors[i - 1]}, "
                f"{ordinal(i + 1)} is {self._option_tenors[i]}",
            )
        if len(self._inclusion) == 1:
            self._inclusion = [self._inclusion[0]] * self._n_option_tenors
        else:
            qassert.require(
                self._n_option_tenors == len(self._inclusion),
                f"mismatch between number of option tenors ({self._n_option_tenors}) "
                f"and number of inclusion's flags ({len(self._inclusion)})",
            )

    def _initialize_option_dates_and_times(self) -> None:
        self._option_dates = [self.option_date_from_tenor(tenor) for tenor in self._option_tenors]
        self._option_times = [self.time_from_reference(d) for d in self._option_dates]
        self._actual_option_times[:] = [
            t for t, included in zip(self._option_times, self._inclusion, strict=True) if included
        ]
        # C++ does not empty this list, so it grows with every call
        self._actual_option_tenors += [
            tenor for tenor, included in zip(self._option_tenors, self._inclusion, strict=True) if included
        ]

    def _read_volatilities(self) -> None:
        self._actual_vols[:] = [
            quote.value() for quote, included in zip(self._vol_handles, self._inclusion, strict=True) if included
        ]

    # --- LazyObject --------------------------------------------------------

    def _calculate(self) -> None:
        if self._calculated:
            return
        # as in C++, set first and taken back if the fit fails
        self._calculated = True
        try:
            self._read_volatilities()
            self._interpolation.update()
        except Exception:
            self._calculated = False
            raise

    def update(self) -> None:
        if self._moving:
            d = ObservableSettings().evaluation_date_or_today()
            if self._evaluation_date != d:
                self._evaluation_date = d
                # C++ does this before the base class forgets the old reference
                # date, so the dates are those of the old one
                self._initialize_option_dates_and_times()
        self._calculated = False
        super().update()

    # --- inspectors of the last fit ----------------------------------------

    def a(self) -> float:
        return self._interpolation.a()

    def b(self) -> float:
        return self._interpolation.b()

    def c(self) -> float:
        return self._interpolation.c()

    def d(self) -> float:
        return self._interpolation.d()

    def rms_error(self) -> float:
        return self._interpolation.rms_error()

    def max_error(self) -> float:
        return self._interpolation.max_error()

    def end_criteria(self) -> Type:
        return self._interpolation.end_criteria()

    def k_values(self) -> list[float]:
        """The factor for each included tenor. C++ ``k()``."""
        return self._interpolation.k()

    def k_at_time(self, t: float) -> float:
        """The factor at ``t``. C++ ``k(Time)``."""
        return self._interpolation.k_at(t, self._actual_option_times)

    # --- inspectors --------------------------------------------------------

    def option_tenors(self) -> list[Period]:
        return list(self._option_tenors)

    def option_tenors_in_interpolation(self) -> list[Period]:
        return list(self._actual_option_tenors)

    def option_dates(self) -> list[Date]:
        return list(self._option_dates)

    def option_times(self) -> list[float]:
        return list(self._option_times)

    # --- TermStructure / VolatilityTermStructure ---------------------------

    def max_date(self) -> Date:
        self._calculate()
        return self.option_date_from_tenor(self._option_tenors[-1])

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    # --- BlackAtmVolCurve hooks --------------------------------------------

    def _atm_vol_impl(self, t: float) -> float:
        self._calculate()
        return self.k_at_time(t) * self._interpolation(t, allow_extrapolation=True)

    def _atm_variance_impl(self, t: float) -> float:
        vol = self._atm_vol_impl(t)
        return vol * vol * t

    def accept(self, visitor: object) -> None:
        """Hand this curve to a visitor.

        # C++ parity: ``AbcdAtmVolCurve::accept``; the ``isinstance`` check is the
        # ``dynamic_cast``.
        """
        if not isinstance(visitor, Visitor):
            qassert.fail("not a AbcdAtmVolCurve visitor")
        visitor.visit(self)


__all__ = ["AbcdAtmVolCurve"]
