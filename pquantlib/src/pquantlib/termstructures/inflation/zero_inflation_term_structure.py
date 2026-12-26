"""ZeroInflationTermStructure — abstract base for zero-coupon inflation curves.

# C++ parity: ql/termstructures/inflationtermstructure.{hpp,cpp} (v1.42.1) —
   ``ZeroInflationTermStructure`` class.

Concrete subclasses (L7-B InterpolatedZeroInflationCurve /
PiecewiseZeroInflationCurve) implement ``_zero_rate_impl(t)`` and
``max_date()``. The public ``zero_rate(d, extrapolate)`` enforces the
inflation-period bucketing rule (the zero rate is constant within a
period because zero fixings are non-interpolated), then applies any
configured seasonality correction.

The three overloads of ``zeroRate`` are ``zero_rate`` (date),
``zero_rate_at_time`` (time) and ``zero_rate_with_lag``, which C++
deprecates.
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


class ZeroInflationTermStructure(InflationTermStructure):
    """Abstract base for zero-coupon inflation rate curves.

    Concrete subclasses must implement ``_zero_rate_impl(t)`` and
    ``max_date()``.
    """

    def __init__(
        self,
        *,
        base_date: Date,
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
            seasonality=seasonality,
            reference_date=reference_date,
            calendar=calendar,
            settlement_days=settlement_days,
        )

    @abstractmethod
    def _zero_rate_impl(self, t: float) -> float:
        """Raw zero-inflation rate at time ``t``. Concrete classes override."""

    def zero_rate(self, d: Date, extrapolate: bool = False) -> float:
        """Zero-coupon inflation rate at the start of the period containing ``d``.

        # C++ parity: ``ZeroInflationTermStructure::zeroRate(const Date&,
        # bool)``. Buckets the date to its inflation period (because zero
        # fixings are non-interpolated), checks range, then optionally
        # applies the seasonality correction at ``d``.
        """
        return self._lagged_zero_rate(d, Period(0, TimeUnit.Days), False, extrapolate)

    @deprecated("Use the overload without a lag instead")
    def zero_rate_with_lag(
        self, d: Date, inst_obs_lag: Period, force_linear_interpolation: bool = False, extrapolate: bool = False
    ) -> float:
        """Zero-coupon inflation rate for the period that contains ``d`` minus a lag.

        A lag of -1 day is no lag. With linear interpolation the rate moves from the start of the period to the start
        of the next one; as in C++ the distance is that of ``d`` itself and not of the lagged date, and only ``d`` is
        checked against the range.

        # C++ parity: ``ZeroInflationTermStructure::zeroRate(const Date&, const Period&, bool, bool)``
        # (inflationtermstructure.cpp:136-170, v1.44.1).
        """
        return self._lagged_zero_rate(d, inst_obs_lag, force_linear_interpolation, extrapolate)

    def _lagged_zero_rate(
        self, d: Date, inst_obs_lag: Period, force_linear_interpolation: bool, extrapolate: bool
    ) -> float:
        lagged = d - (Period(0, TimeUnit.Days) if inst_obs_lag == Period(-1, TimeUnit.Days) else inst_obs_lag)
        start, end = inflation_period(lagged, self.frequency())
        if force_linear_interpolation:
            following = end + 1
            self.check_range(d, extrapolate)
            z1 = self._zero_rate_impl(self.time_from_reference(start))
            z2 = self._zero_rate_impl(self.time_from_reference(following))
            rate = z1 + (z2 - z1) * ((d - start) / (following - start))
        else:
            self.check_range(start, extrapolate)
            rate = self._zero_rate_impl(self.time_from_reference(start))
        season = self.seasonality()
        return rate if season is None else season.correct_zero_rate(lagged, rate, self)

    def zero_rate_at_time(self, t: float, extrapolate: bool = False) -> float:
        """Raw zero-rate at time ``t`` — no seasonality, no lag, no bucketing.

        # C++ parity: ``ZeroInflationTermStructure::zeroRate(Time, bool)``.
        # Power-user override; clients that need correct lag/seasonality
        # handling should call ``zero_rate(d, ...)`` instead.
        """
        self.check_time_range(t, extrapolate)
        return self._zero_rate_impl(t)
