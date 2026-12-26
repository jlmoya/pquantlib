"""FRA sample: a curve made of forward-rate agreements, and the value of such agreements before and after a shift.

# C++ parity: Examples/FRA/FRA.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Final

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import rate

# months to the start of the agreement, and its market quote
_QUOTES: Final = ((1, 0.030), (2, 0.031), (3, 0.032), (6, 0.033), (9, 0.034))


def run() -> None:
    print()
    todays_date = Date.from_ymd(23, Month.May, 2006)
    ObservableSettings().evaluation_date = todays_date

    index = Euribor.three_months()
    calendar = index.fixing_calendar()
    convention = index.business_day_convention()
    settlement_date = calendar.advance(todays_date, index.fixing_days(), TimeUnit.Days)
    print(f"Today: {todays_date.weekday()}, {todays_date}")
    print(f"Settlement date: {settlement_date.weekday()}, {settlement_date}")

    quotes = {months: SimpleQuote(value) for months, value in _QUOTES}
    curve = PiecewiseYieldCurve(
        traits=Discount,
        reference_date=settlement_date,
        instruments=[
            FraRateHelper(
                quote,
                months_to_start=months,
                months_to_end=months + 3,
                fixing_days=index.fixing_days(),
                calendar=calendar,
                convention=convention,
                end_of_month=index.end_of_month(),
                day_counter=index.day_counter(),
            )
            for months, quote in quotes.items()
        ],
        day_counter=ActualActual(Convention.ISDA),
    )
    forecasting_index = Euribor.three_months(curve)

    def table(heading: str, strikes: dict[int, float], expected: str) -> None:
        for months, strike in strikes.items():
            value_date = calendar.advance(settlement_date, months, TimeUnit.Months, convention)
            fra = ForwardRateAgreement(forecasting_index, value_date, PositionType.Long, strike, 100.0)
            print(f"{heading}{months}")
            print(f"strike FRA rate: {rate(strike)}")
            print(f"FRA 3m forward rate: {fra.forward_rate()}")
            print(f"FRA market quote: {rate(quotes[months].value())}")
            print(f"FRA amount [should be {expected}]: {fra.amount():g}")
            print(f"FRA NPV [should be {expected}]: {fra.npv():g}")
            print()

    print()
    print("Test FRA construction, NPV calculation, and FRA purchase")
    print()
    table("3m Term FRA, Months to Start: ", dict(_QUOTES), "zero")

    print()
    print()
    print("Now take a 100 basis-point upward shift in FRA quotes and examine NPV")
    print()
    shift = 0.01
    for months, value in _QUOTES:
        quotes[months].set_value(value + shift)
    strikes = {months: value + shift - shift for months, value in _QUOTES}
    table("3m Term FRA, 100 notional, Months to Start = ", strikes, "positive")


if __name__ == "__main__":
    run()
