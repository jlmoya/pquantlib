"""YoYInflationTermStructure — abstract base for year-on-year inflation curves.

# C++ parity: ql/termstructures/inflationtermstructure.{hpp,cpp} (v1.42.1) —
   ``YoYInflationTermStructure`` class.

Concrete subclasses (L7-B InterpolatedYoYInflationCurve /
PiecewiseYoYInflationCurve) implement ``_yoy_rate_impl(t)`` and
``max_date()``.
"""

from __future__ import annotations

from abc import abstractmethod
from warnings import deprecated

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.inflation_index import inflation_period
from pquantlib.termstructures.inflation.inflation_term_structure import (
    InflationTermStructure,
)
from pquantlib.termstructures.inflation.seasonality import Seasonality
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class YoYInflationTermStructure(InflationTermStructure):
    """Abstract base for year-on-year inflation rate curves."""

    def __init__(
        self,
        *,
        base_date: Date,
        base_yoy_rate: float,
        frequency: Frequency,
        day_counter: DayCounter,
        observation_lag: Period | None = None,
        nominal_term_structure: YieldTermStructureProtocol | None = None,
        seasonality: Seasonality | None = None,
        reference_date: Date | None = None,
        calendar: Calendar | None = None,
        settlement_days: int | None = None,
    ) -> None:
        super().__init__(
            base_date=base_date,
            frequency=frequency,
            day_counter=day_counter,
            observation_lag=observation_lag,
            nominal_term_structure=nominal_term_structure,
            base_rate=base_yoy_rate,
            seasonality=seasonality,
            reference_date=reference_date,
            calendar=calendar,
            settlement_days=settlement_days,
        )

    @abstractmethod
    def _yoy_rate_impl(self, t: float) -> float:
        """Raw year-on-year rate at time ``t``. Concrete classes override."""

    def yoy_rate(self, d: Date, extrapolate: bool = False) -> float:
        """Year-on-year inflation rate at the start of the period containing ``d``.

        # C++ parity: ``YoYInflationTermStructure::yoyRate(const Date&, bool)``.
        # Bucket the date to its inflation period, check range, apply
        # seasonality correction (if any) via correctYoYRate.
        """
        return self._lagged_yoy_rate(d, Period(0, TimeUnit.Days), False, extrapolate)

    @deprecated("Use the overload without a lag instead")
    def yoy_rate_with_lag(
        self, d: Date, inst_obs_lag: Period, force_linear_interpolation: bool = False, extrapolate: bool = False
    ) -> float:
        """Year-on-year inflation rate for the period that contains ``d`` minus a lag.

        A lag of -1 day is no lag. With linear interpolation the rate moves from the start of the period to the start
        of the next one, and only ``d`` is checked against the range.

        # C++ parity: ``YoYInflationTermStructure::yoyRate(const Date&, const Period&, bool, bool)``
        # (inflationtermstructure.cpp:212-246, v1.44.1).
        """
        return self._lagged_yoy_rate(d, inst_obs_lag, force_linear_interpolation, extrapolate)

    def _lagged_yoy_rate(
        self, d: Date, inst_obs_lag: Period, force_linear_interpolation: bool, extrapolate: bool
    ) -> float:
        lagged = d - (Period(0, TimeUnit.Days) if inst_obs_lag == Period(-1, TimeUnit.Days) else inst_obs_lag)
        start, end = inflation_period(lagged, self.frequency())
        if force_linear_interpolation:
            following = end + 1
            self.check_range(d, extrapolate)
            y1 = self._yoy_rate_impl(self.time_from_reference(start))
            y2 = self._yoy_rate_impl(self.time_from_reference(following))
            rate = y1 + (y2 - y1) * ((lagged - start) / (following - start))
        else:
            self.check_range(start, extrapolate)
            rate = self._yoy_rate_impl(self.time_from_reference(start))
        season = self.seasonality()
        return rate if season is None else season.correct_yoy_rate(lagged, rate, self)

    def yoy_rate_at_time(self, t: float, extrapolate: bool = False) -> float:
        """Raw YoY rate at time ``t``. # C++ parity: ``yoyRate(Time, bool)``."""
        self.check_time_range(t, extrapolate)
        return self._yoy_rate_impl(t)
