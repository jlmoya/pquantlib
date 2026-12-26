"""The swaption market that the cases of the volatility matrix and of the cube share.

# C++ parity: test-suite/swaptionvolstructuresutilities.hpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def quotes(rows: Sequence[Sequence[float]]) -> list[list[SimpleQuote]]:
    return [[SimpleQuote(value) for value in row] for row in rows]


class SwaptionMarketConventions:
    calendar = TARGET()
    option_bdc = BusinessDayConvention.ModifiedFollowing
    day_counter = Actual365Fixed()


class AtmVolatility:
    options = (Period(1, TimeUnit.Months), Period(6, TimeUnit.Months), years(1), years(5), years(10), years(30))
    swaps = (years(1), years(5), years(10), years(30))
    vols = (
        (0.1300, 0.1560, 0.1390, 0.1220),
        (0.1440, 0.1580, 0.1460, 0.1260),
        (0.1600, 0.1590, 0.1470, 0.1290),
        (0.1640, 0.1470, 0.1370, 0.1220),
        (0.1400, 0.1300, 0.1250, 0.1100),
        (0.1130, 0.1090, 0.1070, 0.0930),
    )

    def __init__(self) -> None:
        self.vols_handle = quotes(self.vols)

    def matrix(
        self,
        reference_date: Date | None = None,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        shifts: Sequence[Sequence[float]] | None = None,
    ) -> SwaptionVolatilityMatrix:
        """The matrix on the quotes; without ``reference_date`` it moves with the evaluation date."""
        return SwaptionVolatilityMatrix(
            reference_date=reference_date,
            settlement_days=0 if reference_date is None else None,
            calendar=SwaptionMarketConventions.calendar,
            business_day_convention=SwaptionMarketConventions.option_bdc,
            option_tenors=list(self.options),
            swap_tenors=list(self.swaps),
            volatilities=self.vols_handle,
            day_counter=SwaptionMarketConventions.day_counter,
            volatility_type=volatility_type,
            shifts=shifts,
        )


class VolatilityCube:
    options = (years(1), years(10), years(30))
    swaps = (years(2), years(10), years(30))
    strike_spreads = (-0.020, -0.005, 0.000, 0.005, 0.020)
    vol_spreads = (
        (0.0599, 0.0049, 0.0000, -0.0001, 0.0127),
        (0.0729, 0.0086, 0.0000, -0.0024, 0.0098),
        (0.0738, 0.0102, 0.0000, -0.0039, 0.0065),
        (0.0465, 0.0063, 0.0000, -0.0032, -0.0010),
        (0.0558, 0.0084, 0.0000, -0.0050, -0.0057),
        (0.0576, 0.0083, 0.0000, -0.0043, -0.0014),
        (0.0437, 0.0059, 0.0000, -0.0030, -0.0006),
        (0.0533, 0.0078, 0.0000, -0.0045, -0.0046),
        (0.0545, 0.0079, 0.0000, -0.0042, -0.0020),
    )

    def __init__(self) -> None:
        self.vol_spreads_handle = quotes(self.vol_spreads)
