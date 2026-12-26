"""InflationIndex / ZeroInflationIndex / YoYInflationIndex abstracts.

# C++ parity: ql/indexes/inflationindex.{hpp,cpp} (v1.43).

C++ structure:

* ``InflationIndex`` extends ``Index`` and holds
  ``familyName_, region_, revised_, frequency_, availabilityLag_, currency_``.
  Its ``name()`` accessor formats as ``"<region.name()> <familyName_>"`` (e.g.
  ``"EU HICP"``); ``fixingCalendar()`` returns ``NullCalendar`` (inflation
  indexes are observed at month/quarter granularity, not daily).
* ``ZeroInflationIndex`` extends ``InflationIndex`` and adds a forecasting
  path through a ``ZeroInflationTermStructure`` handle. We keep the
  abstract slot for the term-structure handle as ``object | None`` to avoid
  circular imports between ``pquantlib.indexes.inflation`` and
  ``pquantlib.termstructures.inflation``; the concrete handle is set by
  L7-B once curves land.
* ``YoYInflationIndex`` extends ``InflationIndex`` with two construction
  modes: a *ratio* mode (built on an underlying ``ZeroInflationIndex``) and
  a *quoted* mode (own family/region/etc.). The ratio mode computes past
  fixings as ``underlying.fixing(d) / underlying.fixing(d - 12m) - 1.0``;
  the quoted mode stores YoY fixings directly. Both forecast on their own
  YoY curve.

Python divergences from C++:

- The C++ class hierarchy keeps ``interpolated_`` on
  ``YoYInflationIndex`` only. The L7-A spec collapses ``interpolated`` up
  onto the abstract for ergonomic uniformity. For ``ZeroInflationIndex``,
  ``interpolated()`` always returns ``False`` (zero inflation fixings are
  always non-interpolated in C++, see ``ZeroInflationIndex::needsForecast``).
- The Python ``maturity_date(fixing_date)`` convenience returns the end
  of the C++ ``inflationPeriod(fixing_date, frequency).second`` interval.
  This is not on the C++ class but is the natural ``Index.maturityDate``
  semantics for inflation indexes (the period during which the fixing is
  available).
- ``past_fixing`` raises when nothing is stored, as for the other indexes;
  C++ returns its null value there.
"""

from __future__ import annotations

from abc import abstractmethod
from functools import lru_cache
from typing import Protocol, cast, runtime_checkable
from warnings import deprecated

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.indexes.index import Index
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.region import Region
from pquantlib.math.ieee import power
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import observe, stop_observing
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class _DayCounterLike(Protocol):
    """Structural subset of DayCounter used by inflation_year_fraction.

    Local Protocol to avoid the circular import that a direct import of
    ``pquantlib.daycounters.day_counter.DayCounter`` would create
    (daycounters → currencies → indexes/inflation).
    """

    def year_fraction(self, d1: Date, d2: Date) -> float: ...


@runtime_checkable
class _ZeroInflationTSLike(Protocol):
    """Structural subset of ``ZeroInflationTermStructure`` used by
    ``ZeroInflationIndex._forecast_fixing``.

    Avoids the circular import on
    ``pquantlib.termstructures.inflation.zero_inflation_term_structure``.
    """

    def base_date(self) -> Date: ...
    def zero_rate(self, d: Date, extrapolate: bool = False) -> float: ...
    def day_counter(self) -> _DayCounterLike: ...


@runtime_checkable
class _YoYInflationTSLike(Protocol):
    """Structural subset of ``YoYInflationTermStructure`` used by
    ``YoYInflationIndex._forecast_fixing``.

    Avoids the circular import on
    ``pquantlib.termstructures.inflation.yoy_inflation_term_structure``.
    """

    def yoy_rate(self, d: Date, extrapolate: bool = False) -> float: ...


def inflation_year_fraction(
    f: Frequency,
    index_is_interpolated: bool,
    day_counter: _DayCounterLike,
    d1: Date,
    d2: Date,
) -> float:
    """Compute the year-fraction between two inflation dates.

    # C++ parity: ``inflationYearFraction`` in
    # ql/termstructures/inflationtermstructure.cpp (v1.42.1).

    For *interpolated* indexes, the year-fraction is the raw
    ``dayCounter.year_fraction(d1, d2)``. For *non-interpolated*
    indexes the fixings are constant within an inflation period, so the
    inflation-time between two dates is computed between the *period
    starts* containing each date.
    """
    if index_is_interpolated:
        return day_counter.year_fraction(d1, d2)
    lim_d1 = inflation_period(d1, f)
    lim_d2 = inflation_period(d2, f)
    return day_counter.year_fraction(lim_d1[0], lim_d2[0])


def inflation_period(d: Date, f: Frequency) -> tuple[Date, Date]:
    """Return ``(start, end)`` of the inflation period containing ``d``.

    # C++ parity: ql/termstructures/inflationtermstructure.cpp —
    # ``inflationPeriod(const Date&, Frequency)``. We host the helper here
    # (rather than under termstructures/inflation/) because the inflation
    # index abstract already needs it for ``maturity_date()`` and we want
    # to avoid a circular import once curves land.
    """
    return _inflation_period(d, f)


# A bootstrap asks for the same periods again and again.
@lru_cache(maxsize=8192)
def _inflation_period(d: Date, f: Frequency) -> tuple[Date, Date]:
    month = d.month()
    year = d.year()
    f_int = int(f)
    if f in (
        Frequency.Annual,
        Frequency.Semiannual,
        Frequency.EveryFourthMonth,
        Frequency.Quarterly,
        Frequency.Bimonthly,
    ):
        n_months = 12 // f_int
        start_month_int = month - (month - 1) % n_months
        end_month_int = start_month_int + n_months - 1
    elif f == Frequency.Monthly:
        start_month_int = end_month_int = month
    else:
        qassert.fail(f"Frequency not handled: {f}")
    start = Date.from_ymd(1, Month(start_month_int), year)
    end = Date.end_of_month(Date.from_ymd(1, Month(end_month_int), year))
    return start, end


class InflationIndex(Index):
    """Abstract base for inflation-rate indexes.

    # C++ parity: ``InflationIndex`` in ql/indexes/inflationindex.hpp. The
    # constructor signature follows the C++ one plus a Python-side
    # ``interpolated`` flag (see module docstring).
    """

    def __init__(
        self,
        family_name: str,
        region: Region,
        revised: bool,
        interpolated: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
    ) -> None:
        super().__init__()
        self._family_name: str = family_name
        self._region: Region = region
        self._revised: bool = revised
        self._interpolated: bool = interpolated
        self._frequency: Frequency = frequency
        self._availability_lag: Period = availability_lag
        self._currency: Currency = currency
        # C++ parity: InflationIndex constructor builds
        # ``name_ = region_.name() + " " + familyName_``.
        self._name: str = f"{region.name()} {family_name}"

        ObservableSettings().register_with(self)
        IndexManager().notifier(self._name).register_with(self)

    # ---- Index interface ----------------------------------------------

    def name(self) -> str:
        """Formatted name: ``"<region.name()> <family_name>"``."""
        return self._name

    def fixing_calendar(self) -> Calendar:
        """Inflation indexes use a NullCalendar.

        # C++ parity: ``InflationIndex::fixingCalendar`` returns
        # ``NullCalendar``. Inflation fixings are monthly/quarterly and
        # not date-bound at daily granularity.
        """
        return NullCalendar()

    def is_valid_fixing_date(self, fixing_date: Date) -> bool:
        """C++ parity: ``isValidFixingDate`` is ``true`` for inflation indexes."""
        del fixing_date
        return True

    @abstractmethod
    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float:
        """Inflation fixing on ``fixing_date``. Concrete classes implement."""

    def add_fixing(self, fixing_date: Date, fixing: float, force_overwrite: bool = False) -> None:
        """Store the fixing for each day of the inflation period of ``fixing_date``.

        # C++ parity: ``InflationIndex::addFixing`` (inflationindex.cpp:135-151).
        """
        start, end = inflation_period(fixing_date, self._frequency)
        days = [start + i for i in range(end - start + 1)]
        self.add_fixings(days, [fixing] * len(days), force_overwrite)

    def last_fixing_date(self) -> Date:
        """First day of the last period with a stored fixing.

        # C++ parity: ``lastFixingDate`` of the zero and of the year-on-year index.
        """
        fixings = self.time_series()
        qassert.require(not fixings.empty(), f"no fixings stored for {self.name()}")
        start, _ = inflation_period(fixings.last_date(), self._frequency)
        return start

    # ---- inspectors ---------------------------------------------------

    def family_name(self) -> str:
        return self._family_name

    def region(self) -> Region:
        return self._region

    def revised(self) -> bool:
        return self._revised

    @deprecated("Indexes no longer interpolate, coupons do")
    def interpolated(self) -> bool:
        """Return whether the index uses linear interpolation between fixings.

        .. deprecated:: 1.43
           Indexes no longer interpolate, coupons do.

        # C++ parity: ``YoYInflationIndex::interpolated`` was marked
        # ``[[deprecated("Indexes no longer interpolate, coupons do")]]`` in
        # v1.43 (inflationindex.hpp:235-239), along with the ``interpolated_``
        # member itself. Only ``YoYInflationIndex`` carries this in C++; we
        # hoist it onto the abstract per L7-A spec. ``ZeroInflationIndex``
        # always returns ``False`` (zero fixings are non-interpolated).
        """
        return self._interpolated

    def frequency(self) -> Frequency:
        return self._frequency

    def availability_lag(self) -> Period:
        return self._availability_lag

    def currency(self) -> Currency:
        return self._currency

    def _is_unpublished(self, latest_needed_date: Date) -> bool:
        """The part that ``needsForecast`` of both C++ index classes has in common."""
        today = ObservableSettings().evaluation_date_or_today()
        start, end = inflation_period(today - self._availability_lag, self._frequency)
        if latest_needed_date < start:
            # well before the availability lag: the fixing must be provided
            return False
        if latest_needed_date > end:
            # it cannot be available yet, even if a value is stored
            return True
        # it might be there
        return self.time_series()[latest_needed_date] is None


class ZeroInflationIndex(InflationIndex):
    """Base class for zero-inflation (CPI-style) indexes.

    # C++ parity: ``ZeroInflationIndex`` in ql/indexes/inflationindex.hpp.
    # The Handle<ZeroInflationTermStructure> handle is stored as a generic
    # ``object | None`` to avoid an import cycle; L7-B will install the
    # concrete handle type via the InflationTermStructure Protocol.
    """

    def __init__(
        self,
        family_name: str,
        region: Region,
        revised: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
        ts: object | None = None,
    ) -> None:
        # C++ parity: ZeroInflationIndex always has interpolated=False
        # (see ZeroInflationIndex::needsForecast comment).
        super().__init__(
            family_name=family_name,
            region=region,
            revised=revised,
            interpolated=False,
            frequency=frequency,
            availability_lag=availability_lag,
            currency=currency,
        )
        self._zero_inflation_ts: object | None = ts
        observe(self, ts)

    def zero_inflation_term_structure(self) -> object | None:
        """Return the zero-inflation term-structure handle, if any.

        # C++ parity: returns ``Handle<ZeroInflationTermStructure>``.
        # Typed as ``object`` here to break the import cycle until L7-B.
        """
        return self._zero_inflation_ts

    def set_zero_inflation_term_structure(self, ts: object | None, follow: bool = True) -> None:
        """Forecast on another curve, or on none: what relinking the ``Handle`` does in C++.

        ``follow=False`` is for a curve under construction. Neither the relinking nor the
        changes of the curve reach the observers of the index, as if a C++ caller had
        unregistered the index from the handle.
        """
        stop_observing(self, self._zero_inflation_ts)
        self._zero_inflation_ts = ts
        if follow:
            observe(self, ts)
            self.update()

    def maturity_date(self, fixing_date: Date) -> Date:
        """Return the end of the inflation period containing ``fixing_date``.

        # C++ parity: not on C++ ``ZeroInflationIndex`` directly. Mirrors
        # the natural ``Index::maturityDate`` semantics for an inflation
        # index — the end of the period during which the fixing applies.
        # Computed as ``inflationPeriod(fixing_date, frequency()).second``.
        """
        _, end = inflation_period(fixing_date, self.frequency())
        return end

    def needs_forecast(self, fixing_date: Date) -> bool:
        """Whether the fixing cannot be known yet, or is not known although it could be.

        # C++ parity: ``ZeroInflationIndex::needsForecast`` (inflationindex.cpp:197-220).
        """
        # Zero-index fixings are never interpolated.
        latest_needed_date, _ = inflation_period(fixing_date, self.frequency())
        return self._is_unpublished(latest_needed_date)

    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float:
        """A past fixing, or a forecast if the date is too recent for one.

        # C++ parity: ``ZeroInflationIndex::fixing`` (inflationindex.cpp:165-177),
        # which ignores ``forecastTodaysFixing`` as well.
        """
        del forecast_todays_fixing
        if self.needs_forecast(fixing_date):
            return self._forecast_fixing(fixing_date)
        stored = self.past_fixing(fixing_date)
        if stored is None:
            start, _ = inflation_period(fixing_date, self._frequency)
            qassert.fail(f"Missing {self.name()} fixing for {start}")
        return stored

    def past_fixing(self, fixing_date: Date) -> float | None:
        """The value stored for the period of ``fixing_date``, or ``None`` if there is none.

        # C++ parity: ``ZeroInflationIndex::pastFixing`` (inflationindex.cpp:179-183).
        """
        start, _ = inflation_period(fixing_date, self._frequency)
        return self.time_series()[start]

    def clone(self, ts: object | None) -> ZeroInflationIndex:
        """The same index, with the same history, on another curve.

        # C++ parity: ``ZeroInflationIndex::clone`` (inflationindex.cpp:245-249).
        """
        return ZeroInflationIndex(
            family_name=self._family_name,
            region=self._region,
            revised=self._revised,
            frequency=self._frequency,
            availability_lag=self._availability_lag,
            currency=self._currency,
            ts=ts,
        )

    def _forecast_fixing(self, fixing_date: Date) -> float:
        """Grow the fixing at the base date of the curve to ``fixing_date``.

        # C++ parity: ``ZeroInflationIndex::forecastFixing`` (inflationindex.cpp:222-242).
        """
        qassert.require(self._zero_inflation_ts is not None, "empty Handle cannot be dereferenced")
        ts = cast(_ZeroInflationTSLike, self._zero_inflation_ts)
        base_date = ts.base_date()
        qassert.require(
            not self.needs_forecast(base_date),
            f"{self.name()} index fixing at base date {base_date} is not available",
        )
        base_fixing = self.fixing(base_date)
        period_start, _ = inflation_period(fixing_date, self.frequency())
        z1 = ts.zero_rate(period_start, False)
        t1 = inflation_year_fraction(
            self.frequency(),
            False,
            ts.day_counter(),
            base_date,
            period_start,
        )
        if z1 <= -1.0:
            return 0.0
        return base_fixing * power(1.0 + z1, t1)


class YoYInflationIndex(InflationIndex):
    """Base class for year-on-year inflation indexes.

    # C++ parity: ``YoYInflationIndex`` in ql/indexes/inflationindex.hpp.
    # Two construction modes:
    #
    # * Quoted mode (this class's constructor): the YoY fixings are stored
    #   directly; ``ratio()`` returns ``False``.
    # * Ratio mode (``from_underlying`` classmethod): YoY is the ratio of
    #   two zero-inflation fixings; ``ratio()`` returns ``True``. The
    #   underlying ZeroInflationIndex provides the past fixings.
    """

    def __init__(
        self,
        family_name: str,
        region: Region,
        revised: bool,
        interpolated: bool,
        frequency: Frequency,
        availability_lag: Period,
        currency: Currency,
        ts: object | None = None,
    ) -> None:
        super().__init__(
            family_name=family_name,
            region=region,
            revised=revised,
            interpolated=interpolated,
            frequency=frequency,
            availability_lag=availability_lag,
            currency=currency,
        )
        # C++ parity: quoted-mode YoYInflationIndex sets ratio_ = false.
        self._ratio: bool = False
        self._underlying: ZeroInflationIndex | None = None
        self._yoy_inflation_ts: object | None = ts
        observe(self, ts)

    @classmethod
    def from_underlying(
        cls,
        underlying: ZeroInflationIndex,
        interpolated: bool = False,
        ts: object | None = None,
    ) -> YoYInflationIndex:
        """Construct a YoY index as a ratio of two zero-inflation fixings.

        # C++ parity: ``YoYInflationIndex(const ext::shared_ptr<
        # ZeroInflationIndex>&, ...)`` — the ratio-mode constructor.
        # Family/region/etc. are forwarded from the underlying, with the
        # family name prefixed by ``"YYR_"``.
        """
        instance = cls(
            family_name=f"YYR_{underlying.family_name()}",
            region=underlying.region(),
            revised=underlying.revised(),
            interpolated=interpolated,
            frequency=underlying.frequency(),
            availability_lag=underlying.availability_lag(),
            currency=underlying.currency(),
            ts=ts,
        )
        instance._ratio = True
        instance._underlying = underlying
        observe(instance, underlying)
        return instance

    def last_fixing_date(self) -> Date:
        if self._ratio:
            return self._underlying_required().last_fixing_date()
        return super().last_fixing_date()

    def ratio(self) -> bool:
        """Return True iff this YoY index is built as a ratio of an underlying."""
        return self._ratio

    def underlying_index(self) -> ZeroInflationIndex | None:
        return self._underlying

    def yoy_inflation_term_structure(self) -> object | None:
        return self._yoy_inflation_ts

    def set_yoy_inflation_term_structure(self, ts: object | None, follow: bool = True) -> None:
        """Forecast on another curve, or on none; see ``set_zero_inflation_term_structure``."""
        stop_observing(self, self._yoy_inflation_ts)
        self._yoy_inflation_ts = ts
        if follow:
            observe(self, ts)
            self.update()

    def clone(self, ts: object | None) -> YoYInflationIndex:
        """The same index, with the same history, on another curve.

        # C++ parity: ``YoYInflationIndex::clone`` (inflationindex.cpp:389-398).
        # Like there, the clone of an interpolated index is not interpolated.
        """
        if self._ratio:
            return YoYInflationIndex.from_underlying(self._underlying_required(), ts=ts)
        return YoYInflationIndex(
            family_name=self._family_name,
            region=self._region,
            revised=self._revised,
            interpolated=False,
            frequency=self._frequency,
            availability_lag=self._availability_lag,
            currency=self._currency,
            ts=ts,
        )

    def needs_forecast(self, fixing_date: Date) -> bool:
        """Whether the fixing cannot be known yet, or is not known although it could be.

        # C++ parity: ``YoYInflationIndex::needsForecast`` (inflationindex.cpp:298-329).
        """
        start, end = inflation_period(fixing_date, self._frequency)
        latest_needed_date = (
            start if not self._interpolated or fixing_date == start else end + 1
        )
        if self._ratio:
            return self._underlying_required().needs_forecast(latest_needed_date)
        return self._is_unpublished(latest_needed_date)

    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float:
        """A past fixing, or a forecast if the date is too recent for one.

        # C++ parity: ``YoYInflationIndex::fixing`` (inflationindex.cpp:278-285),
        # which ignores ``forecastTodaysFixing`` as well.
        """
        del forecast_todays_fixing
        if self.needs_forecast(fixing_date):
            return self._forecast_fixing(fixing_date)
        return self.past_fixing(fixing_date)

    def past_fixing(self, fixing_date: Date) -> float:
        """The stored rate, or the ratio of the stored fixings of the underlying index.

        # C++ parity: ``YoYInflationIndex::pastFixing`` (inflationindex.cpp:331-370).
        """
        if self._ratio:
            # cpi.py imports this module
            from pquantlib.indexes.inflation.cpi import (  # noqa: PLC0415
                InterpolationType,
                lagged_fixing,
            )

            underlying = self._underlying_required()
            interpolation = (
                InterpolationType.Linear if self._interpolated else InterpolationType.Flat
            )
            no_lag = Period(0, TimeUnit.Months)
            previous_date = fixing_date - Period(1, TimeUnit.Years)
            past = lagged_fixing(underlying, fixing_date, no_lag, interpolation)
            previous = lagged_fixing(underlying, previous_date, no_lag, interpolation)
            return past / previous - 1.0

        start, end = inflation_period(fixing_date, self._frequency)
        y0 = self._stored_rate(start)
        if not self._interpolated or fixing_date == start:
            return y0
        y1 = self._stored_rate(end + 1)
        return y0 + (y1 - y0) * float(fixing_date - start) / float(end + 1 - start)

    def _stored_rate(self, d: Date) -> float:
        value = self.time_series()[d]
        qassert.require(value is not None, f"Missing {self.name()} fixing for {d}")
        assert value is not None
        return value

    def _underlying_required(self) -> ZeroInflationIndex:
        qassert.require(
            self._underlying is not None,
            f"ratio-mode {self.name()} has no underlying index",
        )
        assert self._underlying is not None
        return self._underlying

    def _forecast_fixing(self, fixing_date: Date) -> float:
        """Forecast the YoY rate off the attached curve.

        # C++ parity: ``YoYInflationIndex::forecastFixing``
        # (inflationindex.cpp:372-387) — a non-interpolated index reads the
        # rate at the *start* of the fixing's inflation period, an interpolated
        # one reads it at the fixing date itself.
        """
        qassert.require(
            self._yoy_inflation_ts is not None, "empty Handle cannot be dereferenced"
        )
        ts = cast(_YoYInflationTSLike, self._yoy_inflation_ts)
        # C++ wraps the same read in QL_DEPRECATED_DISABLE_WARNING — the flag
        # is deprecated but still drives the branch.
        if self.interpolated():  # pyright: ignore[reportDeprecated]
            d = fixing_date
        else:
            d, _ = inflation_period(fixing_date, self.frequency())
        return ts.yoy_rate(d)


