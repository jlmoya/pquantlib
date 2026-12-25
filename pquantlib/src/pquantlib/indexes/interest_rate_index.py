"""InterestRateIndex — base for IBOR / swap / overnight indexes.

# C++ parity: ql/indexes/interestrateindex.hpp + .cpp (v1.43)

Stores the common (familyName, tenor, fixingDays, currency, fixingCalendar,
dayCounter) tuple and builds the index ``name`` deterministically as

    f"{familyName}{short_period(tenor)} {dayCounter.name}"

with the special case ``tenor == 1*Days`` rendering as ``ON`` / ``TN`` / ``SN``
for fixingDays 0 / 1 / 2 (matching C++ ``InterestRateIndex::InterestRateIndex``
in interestrateindex.cpp).

Subclasses must override ``maturity_date`` and ``forecast_fixing``.
"""

from __future__ import annotations

from abc import abstractmethod

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.index import Index
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period, short_period
from pquantlib.time.time_unit import TimeUnit


class InterestRateIndex(Index):
    """Abstract base for interest-rate indexes (IBOR / overnight / swap).

    # C++ parity: ql/indexes/interestrateindex.hpp
    """

    def __init__(
        self,
        family_name: str,
        tenor: Period,
        fixing_days: int,
        currency: Currency,
        fixing_calendar: Calendar,
        day_counter: DayCounter,
    ) -> None:
        super().__init__()
        # Normalize ``N*Months`` with N % 12 == 0 to ``(N/12)*Years``
        # (C++ ql/indexes/interestrateindex.cpp lines 39-40).
        if tenor.units == TimeUnit.Months and tenor.length % 12 == 0:
            tenor = Period(tenor.length // 12, TimeUnit.Years)
        self._family_name: str = family_name
        self._tenor: Period = tenor
        self._fixing_days: int = fixing_days
        self._currency: Currency = currency
        self._fixing_calendar: Calendar = fixing_calendar
        self._day_counter: DayCounter = day_counter

        # Build name. C++ idiom: if tenor is 1 day, special-case ``ON``/``TN``/``SN``.
        suffix = ""
        if tenor == Period(1, TimeUnit.Days):
            if fixing_days == 0:
                suffix = "ON"
            elif fixing_days == 1:
                suffix = "TN"
            elif fixing_days == 2:
                suffix = "SN"
            else:
                suffix = short_period(tenor)
        else:
            suffix = short_period(tenor)
        self._name: str = f"{family_name}{suffix} {day_counter.name()}"

        ObservableSettings().register_with(self)
        IndexManager().notifier(self._name).register_with(self)

    # --- Index interface -------------------------------------------------------

    def name(self) -> str:
        return self._name

    def fixing_calendar(self) -> Calendar:
        return self._fixing_calendar

    def is_valid_fixing_date(self, fixing_date: Date) -> bool:
        return self._fixing_calendar.is_business_day(fixing_date)

    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float:
        """The stored fixing of a past date, the forecast of a future one.

        Today's fixing is the stored one if there is one, unless the caller wants the forecast or the settings
        insist on the stored one.

        # C++ parity: ``InterestRateIndex::fixing`` (interestrateindex.cpp:63-95).
        """
        qassert.require(
            self.is_valid_fixing_date(fixing_date),
            f"Fixing date {fixing_date} is not valid",
        )
        settings = ObservableSettings()
        today = settings.evaluation_date_or_today()
        if fixing_date > today or (fixing_date == today and forecast_todays_fixing):
            return self.forecast_fixing(fixing_date)

        stored = self._past_fixing_or_none(fixing_date)
        if stored is not None:
            return stored
        qassert.require(
            fixing_date == today and not settings.enforces_todays_historic_fixings,
            f"Missing {self.name()} fixing for {fixing_date}",
        )
        return self.forecast_fixing(fixing_date)

    def _past_fixing_or_none(self, fixing_date: Date) -> float | None:
        """``past_fixing``, with ``None`` for the null value C++ returns when there is none."""
        return self.past_fixing(fixing_date) if self.has_historical_fixing(fixing_date) else None

    # --- inspectors ------------------------------------------------------------

    def family_name(self) -> str:
        return self._family_name

    def tenor(self) -> Period:
        return self._tenor

    def fixing_days(self) -> int:
        return self._fixing_days

    def currency(self) -> Currency:
        return self._currency

    def day_counter(self) -> DayCounter:
        return self._day_counter

    # --- date calculations -----------------------------------------------------

    def fixing_date(self, value_date: Date) -> Date:
        """Mirror C++ inline ``InterestRateIndex::fixingDate`` — advance ``-fixingDays``."""
        return self._fixing_calendar.advance(value_date, -self._fixing_days, TimeUnit.Days)

    def value_date(self, fixing_date: Date) -> Date:
        """Mirror C++ inline ``InterestRateIndex::valueDate`` — advance ``+fixingDays``."""
        qassert.require(
            self.is_valid_fixing_date(fixing_date),
            f"{fixing_date} is not a valid fixing date",
        )
        return self._fixing_calendar.advance(fixing_date, self._fixing_days, TimeUnit.Days)

    @abstractmethod
    def maturity_date(self, value_date: Date) -> Date:
        """Concrete subclass must define maturity calculation."""

    # --- fixing forecast -------------------------------------------------------

    @abstractmethod
    def forecast_fixing(self, fixing_date: Date) -> float:
        """Concrete subclass forecasts the index fixing from a term structure."""
