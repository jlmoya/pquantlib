"""SwaptionVolatilityDiscrete — abstract base for grid-of-points swaption vol surfaces.

# C++ parity: ql/termstructures/volatility/swaption/swaptionvoldiscrete.{hpp,cpp}
# (v1.43).

Provides the pillar bookkeeping (option_tenors / option_dates /
option_times / swap_tenors / swap_lengths) shared by the
``SwaptionVolatilityMatrix`` family and the cubes. The pillars of a
structure with a floating reference date move at its next calculation;
until then the inspectors return the old ones, as in C++.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import ordinal


class SwaptionVolatilityDiscrete(SwaptionVolatilityStructure, LazyObject):
    """Discrete-pillar swaption-volatility structure base.

    The options are given either as tenors or, for a fixed reference date, as dates.
    """

    def __init__(
        self,
        *,
        business_day_convention: BusinessDayConvention,
        swap_tenors: Sequence[Period],
        calendar: Calendar,
        day_counter: DayCounter,
        option_tenors: Sequence[Period] | None = None,
        option_dates: Sequence[Date] | None = None,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
    ) -> None:
        LazyObject.__init__(self)
        super().__init__(
            business_day_convention=business_day_convention,
            reference_date=reference_date,
            calendar=calendar,
            day_counter=day_counter,
            settlement_days=settlement_days,
        )
        qassert.require(
            (option_tenors is None) is not (option_dates is None), "either option tenors or option dates are needed"
        )
        qassert.require(
            option_dates is None or reference_date is not None, "option dates need a fixed reference date"
        )
        options = option_tenors if option_tenors is not None else option_dates
        assert options is not None
        qassert.require(len(options) > 0, "empty option-tenor vector")
        qassert.require(len(swap_tenors) > 0, "empty swap-tenor vector")
        self._option_tenors: list[Period] = (
            list(option_tenors) if option_tenors is not None else [Period() for _ in options]
        )
        self._option_dates: list[Date] = list(option_dates) if option_dates is not None else []
        self._option_times: list[float] = []
        self._swap_tenors: list[Period] = list(swap_tenors)
        # C++ does not fill the dates in if it was given option dates
        self._interpolator_dates: list[float] = [0.0] * (len(options) + 1)
        if option_dates is None:
            self._check_option_tenors()
            self._initialize_option_dates_and_times()
        else:
            self._check_option_dates(self.reference_date())
            self._initialize_option_times()
        self._check_swap_tenors()
        self._swap_lengths: list[float] = [self.swap_length(p) for p in self._swap_tenors]
        self._cached_reference_date: Date = self.reference_date()

    def _check_option_dates(self, reference: Date) -> None:
        dates = self._option_dates
        qassert.require(
            dates[0] > reference,
            f"first option date ({dates[0]}) must be greater than reference date ({reference})",
        )
        for i in range(1, len(dates)):
            qassert.require(
                dates[i] > dates[i - 1],
                f"non increasing option dates: {ordinal(i)} is {dates[i - 1]}, {ordinal(i + 1)} is {dates[i]}",
            )

    def _check_option_tenors(self) -> None:
        tenors = self._option_tenors
        qassert.require(tenors[0] > Period(0, TimeUnit.Days), f"first option tenor is negative ({tenors[0]})")
        for i in range(1, len(tenors)):
            qassert.require(
                tenors[i] > tenors[i - 1],
                f"non increasing option tenor: {ordinal(i)} is {tenors[i - 1]}, {ordinal(i + 1)} is {tenors[i]}",
            )

    def _check_swap_tenors(self) -> None:
        tenors = self._swap_tenors
        qassert.require(tenors[0] > Period(0, TimeUnit.Days), f"first swap tenor is negative ({tenors[0]})")
        for i in range(1, len(tenors)):
            qassert.require(
                tenors[i] > tenors[i - 1],
                f"non increasing swap tenor: {ordinal(i)} is {tenors[i - 1]}, {ordinal(i + 1)} is {tenors[i]}",
            )

    def _initialize_option_dates_and_times(self) -> None:
        self._option_dates = [self.option_date_from_tenor(p) for p in self._option_tenors]
        self._interpolator_dates = [
            float(d.serial_number()) for d in (self.reference_date(), *self._option_dates)
        ]
        self._initialize_option_times()

    def _initialize_option_times(self) -> None:
        self._option_times = [self.time_from_reference(d) for d in self._option_dates]
        self._option_interpolator: LinearInterpolation = LinearInterpolation(
            np.array([0.0, *self._option_times]), np.array(self._interpolator_dates)
        )

    # --- LazyObject interface --------------------------------------------

    def _perform_calculations(self) -> None:
        if self._moving and self._cached_reference_date != self.reference_date():
            self._cached_reference_date = self.reference_date()
            self._initialize_option_dates_and_times()

    def update(self) -> None:
        super().update()
        LazyObject.update(self)

    # --- inspectors ------------------------------------------------------

    def option_tenors(self) -> list[Period]:
        return list(self._option_tenors)

    def option_dates(self) -> list[Date]:
        return list(self._option_dates)

    def option_times(self) -> list[float]:
        return list(self._option_times)

    def option_date_from_time(self, option_time: float) -> Date:
        """The date at a time, between the option dates by interpolation.

        # C++ parity: ``optionDateFromTime``. As there it fails if option dates were given.
        """
        serial = int(self._option_interpolator(option_time, allow_extrapolation=True))
        first = Date.min_date()
        return first + (serial - first.serial_number())  # refuses the null date

    def swap_tenors(self) -> list[Period]:
        return list(self._swap_tenors)

    def swap_lengths(self) -> list[float]:
        return list(self._swap_lengths)

    # --- TermStructure interface (subclass still must override) ----------

    @abstractmethod
    def max_date(self) -> Date:
        ...

    @abstractmethod
    def _volatility_impl(
        self, option_time: float, swap_length: float, strike: float
    ) -> float:
        ...
