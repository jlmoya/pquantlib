"""StrippedOptionlet — container for exogenous caplet volatilities.

# C++ parity: ql/termstructures/volatility/optionlet/strippedoptionlet.{hpp,cpp}
# (v1.43).

One row of quotes for each option date, and strikes that are the same for all
dates or given date by date.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_base import (
    StrippedOptionletBase,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import ordinal, rate

if TYPE_CHECKING:
    from pquantlib.indexes.ibor_index import IborIndex


def _rows(strikes: Sequence[float] | Sequence[Sequence[float]], n: int) -> list[list[float]]:
    if len(strikes) > 0 and isinstance(strikes[0], Sequence):
        return [list(row) for row in cast("Sequence[Sequence[float]]", strikes)]
    return [list(cast("Sequence[float]", strikes)) for _ in range(n)]


class StrippedOptionlet(StrippedOptionletBase):
    """Caplet volatilities given by the user."""

    def __init__(
        self,
        *,
        settlement_days: int,
        calendar: Calendar,
        business_day_convention: BusinessDayConvention,
        ibor_index: IborIndex,
        optionlet_dates: Sequence[Date],
        strikes: Sequence[float] | Sequence[Sequence[float]],
        optionlet_volatilities: Sequence[Sequence[float | Quote]],
        day_counter: DayCounter,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        displacement: float = 0.0,
    ) -> None:
        super().__init__()
        self._settlement_days: int = settlement_days
        self._calendar: Calendar = calendar
        self._business_day_convention: BusinessDayConvention = business_day_convention
        self._ibor_index: IborIndex = ibor_index
        self._optionlet_dates: list[Date] = list(optionlet_dates)
        self._strikes: list[list[float]] = _rows(strikes, len(optionlet_dates))
        self._quotes: list[list[Quote]] = [
            [v if isinstance(v, Quote) else SimpleQuote(float(v)) for v in row]
            for row in optionlet_volatilities
        ]
        self._day_counter: DayCounter = day_counter
        self._volatility_type: VolatilityType = volatility_type
        self._displacement: float = displacement
        evaluation_date = ObservableSettings().evaluation_date_or_today()
        self._check_inputs(evaluation_date)

        self._optionlet_volatilities: list[list[float]] = [[0.0] * len(row) for row in self._strikes]
        ObservableSettings().register_with(self)
        for row in self._quotes:
            for quote in row:
                quote.register_with(self)

        # as in C++ the times stay those of the first evaluation date
        reference_date = calendar.advance(evaluation_date, settlement_days, TimeUnit.Days)
        self._optionlet_times: list[float] = [
            day_counter.year_fraction(reference_date, d) for d in self._optionlet_dates
        ]

    def _check_inputs(self, evaluation_date: Date) -> None:
        dates, n = self._optionlet_dates, len(self._optionlet_dates)
        qassert.require(n > 0, "empty optionlet tenor vector")
        qassert.require(
            n == len(self._quotes),
            f"mismatch between number of option tenors ({n}) and number of volatility rows "
            f"({len(self._quotes)})",
        )
        qassert.require(dates[0] > evaluation_date, f"first option date ({dates[0]}) is in the past")
        for i in range(1, n):
            qassert.require(
                dates[i] > dates[i - 1],
                f"non increasing option dates: {ordinal(i)} is {dates[i - 1]}, {ordinal(i + 1)} is {dates[i]}",
            )
        qassert.require(
            n == len(self._strikes),
            f"mismatch between number of option tenors ({n}) and number of strikes ({len(self._strikes)})",
        )
        for i, (strikes, quotes) in enumerate(zip(self._strikes, self._quotes, strict=True)):
            qassert.require(
                len(strikes) == len(quotes),
                f"mismatch between number of strikes ({len(strikes)}) and number of vol columns "
                f"at date {i} ({len(quotes)})",
            )
            for j in range(1, len(strikes)):
                # C++ prints the strikes for the first date whatever the date is
                qassert.require(
                    strikes[j - 1] < strikes[j],
                    f"non increasing strikes at date {i}: {ordinal(j)} is {rate(self._strikes[0][j - 1])}, "
                    f"{ordinal(j + 1)} is {rate(self._strikes[0][j])}",
                )

    # --- LazyObject ------------------------------------------------------

    def _perform_calculations(self) -> None:
        self._optionlet_volatilities = [[q.value() for q in row] for row in self._quotes]

    # --- StrippedOptionletBase interface --------------------------------

    def optionlet_strikes(self, i: int) -> list[float]:
        qassert.require(
            i < len(self._strikes),
            f"index ({i}) must be less than optionletStrikes size ({len(self._strikes)})",
        )
        return list(self._strikes[i])

    def optionlet_volatilities(self, i: int) -> list[float]:
        self.calculate()
        qassert.require(
            i < len(self._optionlet_volatilities),
            f"index ({i}) must be less than optionletVolatilities size "
            f"({len(self._optionlet_volatilities)})",
        )
        return list(self._optionlet_volatilities[i])

    def optionlet_fixing_dates(self) -> list[Date]:
        self.calculate()
        return list(self._optionlet_dates)

    def optionlet_fixing_times(self) -> list[float]:
        self.calculate()
        return list(self._optionlet_times)

    def optionlet_maturities(self) -> int:
        return len(self._optionlet_dates)

    def atm_optionlet_rates(self) -> list[float]:
        self.calculate()
        return [self._ibor_index.fixing(d, True) for d in self._optionlet_dates]

    def day_counter(self) -> DayCounter:
        return self._day_counter

    def calendar(self) -> Calendar:
        return self._calendar

    def settlement_days(self) -> int:
        return self._settlement_days

    def business_day_convention(self) -> BusinessDayConvention:
        return self._business_day_convention

    def volatility_type(self) -> VolatilityType:
        return self._volatility_type

    def displacement(self) -> float:
        return self._displacement
