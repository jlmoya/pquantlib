"""MulticurveBootstrapping sample: a curve from Eonia swaps, one for Euribor 6M that discounts on it, and two swaps.

Then the market rate of the 5-year swap changes, and the swaps are priced again. The market data are those of
"Everything You Always Wanted to Know About Multiple Interest Rate Curve Bootstrapping but Were Afraid to Ask",
F. M. Ametrano and M. Bianchetti, April 2, 2013 (http://ssrn.com/abstract=2219548): figures 25 and 31.

# C++ parity: Examples/MulticurveBootstrapping/MulticurveBootstrapping.cpp (v1.44.1).
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Final

from pquantlib import qassert
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.interpolations.log_interpolation import MonotonicLogCubic
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

# overnight deposits: settlement days and rate
_EONIA_DEPOSITS: Final = ((0, 0.0004), (1, 0.0004), (2, 0.0004))

# overnight-indexed swaps: length, and rate against Eonia
_SHORT_OIS: Final = (
    (Period(1, TimeUnit.Weeks), 0.00070),
    (Period(2, TimeUnit.Weeks), 0.00069),
    (Period(3, TimeUnit.Weeks), 0.00078),
    (Period(1, TimeUnit.Months), 0.00074),
)

# those from one meeting of the European Central Bank to the next
_MEETINGS: Final = (
    Date.from_ymd(16, Month.January, 2013),
    Date.from_ymd(13, Month.February, 2013),
    Date.from_ymd(13, Month.March, 2013),
    Date.from_ymd(10, Month.April, 2013),
    Date.from_ymd(8, Month.May, 2013),
    Date.from_ymd(12, Month.June, 2013),
)
_DATED_OIS_RATES: Final = (0.000460, 0.000160, -0.000070, -0.000130, -0.000140)

_LONG_OIS: Final = (
    (Period(15, TimeUnit.Months), 0.00002),
    (Period(18, TimeUnit.Months), 0.00008),
    (Period(21, TimeUnit.Months), 0.00021),
    (Period(2, TimeUnit.Years), 0.00036),
    (Period(3, TimeUnit.Years), 0.00127),
    (Period(4, TimeUnit.Years), 0.00274),
    (Period(5, TimeUnit.Years), 0.00456),
    (Period(6, TimeUnit.Years), 0.00647),
    (Period(7, TimeUnit.Years), 0.00827),
    (Period(8, TimeUnit.Years), 0.00996),
    (Period(9, TimeUnit.Years), 0.01147),
    (Period(10, TimeUnit.Years), 0.0128),
    (Period(11, TimeUnit.Years), 0.01404),
    (Period(12, TimeUnit.Years), 0.01516),
    (Period(15, TimeUnit.Years), 0.01764),
    (Period(20, TimeUnit.Years), 0.01939),
    (Period(25, TimeUnit.Years), 0.02003),
    (Period(30, TimeUnit.Years), 0.02038),
)

_EURIBOR_DEPOSIT_RATE: Final = 0.00312

# forward rate agreements that start after 1, 2, ... 18 months
_FRA_RATES: Final = (
    *(0.002930, 0.002720, 0.002600, 0.002560, 0.002520, 0.002480),
    *(0.002540, 0.002610, 0.002670, 0.002790, 0.002910, 0.003030),
    *(0.003180, 0.003350, 0.003520, 0.003710, 0.003890, 0.004090),
)

# swaps against Euribor 6M: years and rate
_SWAPS: Final = (
    *((3, 0.004240), (4, 0.005760), (5, 0.007620), (6, 0.009540), (7, 0.011350), (8, 0.013030)),
    *((9, 0.014520), (10, 0.015840), (12, 0.018090), (15, 0.020370), (20, 0.021870), (25, 0.022340)),
    *((30, 0.022560), (35, 0.022950), (40, 0.023480), (50, 0.024210), (60, 0.024630)),
)


def _eonia_curve(todays_date: Date) -> PiecewiseYieldCurve:
    eonia = Eonia()
    helpers: list[BootstrapHelper[Any]] = [
        DepositRateHelper(
            SimpleQuote(rate),
            Period(1, TimeUnit.Days),
            settlement_days,
            TARGET(),
            BusinessDayConvention.Following,
            False,
            Actual360(),
        )
        for settlement_days, rate in _EONIA_DEPOSITS
    ]
    helpers += [OISRateHelper(2, length, SimpleQuote(rate), eonia) for length, rate in _SHORT_OIS]
    helpers += [
        OISRateHelper.from_dates(start, end, SimpleQuote(rate), eonia)
        for (start, end), rate in zip(pairwise(_MEETINGS), _DATED_OIS_RATES, strict=True)
    ]
    helpers += [OISRateHelper(2, length, SimpleQuote(rate), eonia) for length, rate in _LONG_OIS]
    curve = PiecewiseYieldCurve(
        traits=Discount,
        reference_date=todays_date,
        instruments=helpers,
        day_counter=Actual365Fixed(),
        interpolator=MonotonicLogCubic(),
    )
    curve.enable_extrapolation()
    return curve


def _euribor_curve(
    settlement_date: Date, discounting_curve: PiecewiseYieldCurve, five_years_rate: SimpleQuote
) -> PiecewiseYieldCurve:
    euribor_6m = Euribor.six_months()
    helpers: list[BootstrapHelper[Any]] = [
        DepositRateHelper(
            SimpleQuote(_EURIBOR_DEPOSIT_RATE),
            Period(6, TimeUnit.Months),
            3,
            TARGET(),
            BusinessDayConvention.Following,
            False,
            Actual360(),
        )
    ]
    helpers += [
        FraRateHelper(SimpleQuote(rate), months, ibor_index=euribor_6m)
        for months, rate in enumerate(_FRA_RATES, start=1)
    ]
    helpers += [
        SwapRateHelper(
            five_years_rate if years == 5 else SimpleQuote(rate),
            Period(years, TimeUnit.Years),
            TARGET(),
            Frequency.Annual,
            BusinessDayConvention.Unadjusted,
            Thirty360(Convention.European),
            euribor_6m,
            discount_curve=discounting_curve,
        )
        for years, rate in _SWAPS
    ]
    # The default accuracy is 1e-12.
    return PiecewiseYieldCurve(
        traits=Discount,
        reference_date=settlement_date,
        instruments=helpers,
        day_counter=Actual365Fixed(),
        interpolator=MonotonicLogCubic(),
        accuracy=1.0e-15,
    )


def _five_year_swap(start: Date, fixed_rate: float, forecasting_curve: PiecewiseYieldCurve) -> VanillaSwap:
    """A payer swap of one million."""
    maturity = start + Period(5, TimeUnit.Years)

    def schedule(frequency: Frequency, convention: BusinessDayConvention) -> Schedule:
        return Schedule.from_rule(
            start,
            maturity,
            Period.from_frequency(frequency),
            TARGET(),
            convention,
            convention,
            DateGeneration.Forward,
            False,
        )

    return VanillaSwap(
        SwapType.Payer,
        1000000.0,
        schedule(Frequency.Annual, BusinessDayConvention.Unadjusted),
        fixed_rate,
        Thirty360(Convention.European),
        schedule(Frequency.Semiannual, BusinessDayConvention.ModifiedFollowing),
        Euribor.six_months(forecasting_curve),
        0.0,
        Actual360(),
    )


def _percent(x: float) -> str:
    return f"{100.0 * x:.2f} %"


def run() -> None:
    print()
    todays_date = Date.from_ymd(11, Month.December, 2012)
    ObservableSettings().evaluation_date = todays_date
    calendar = TARGET()
    settlement_date = calendar.adjust(calendar.advance(todays_date, 2, TimeUnit.Days))
    print(f"Today: {todays_date.weekday()}, {todays_date}")
    print(f"Settlement date: {settlement_date.weekday()}, {settlement_date}")

    five_years_rate = SimpleQuote(dict(_SWAPS)[5])
    discounting_curve = _eonia_curve(todays_date)
    forecasting_curve = _euribor_curve(settlement_date, discounting_curve, five_years_rate)

    fixed_rate = 0.007
    spot_swap = _five_year_swap(settlement_date, fixed_rate, forecasting_curve)
    forward_swap = _five_year_swap(
        calendar.advance(settlement_date, 1, TimeUnit.Years), fixed_rate, forecasting_curve
    )
    engine = DiscountingSwapEngine(discounting_curve)
    spot_swap.set_pricing_engine(engine)
    forward_swap.set_pricing_engine(engine)

    spot_name = f"5-years swap paying {_percent(fixed_rate)}"
    forward_name = f"5-years, 1-year forward swap paying {_percent(fixed_rate)}"
    headers = (" " * (len(forward_name) + 1), "net present value", "fair spread", "fair fixed rate")
    header = " | ".join(headers)
    rule = "-" * len(header)
    double_rule = "=" * len(header)

    def row(name: str, swap: VanillaSwap) -> None:
        columns = (name, f"{swap.npv():.2f}", _percent(swap.fair_spread()), _percent(swap.fair_rate()))
        print(" | ".join(f"{text:>{len(title)}}" for text, title in zip(columns, headers, strict=True)))

    def table() -> None:
        print(double_rule)
        print(f" With 5-year market swap-rate = {_percent(five_years_rate.value())}")
        print(rule)
        print(header)
        print(rule)
        row(spot_name, spot_swap)
        print(rule)
        # The curve was made from this swap.
        error = abs(spot_swap.fair_rate() - five_years_rate.value())
        qassert.require(error < 1e-8, "5-years swap mispriced!")
        row(forward_name, forward_swap)

    table()
    # The curves and the swaps depend on the quote. The forward swap needs the rates for one and for six years, which stay.
    five_years_rate.set_value(0.0090)
    table()
    print(double_rule)


if __name__ == "__main__":
    run()
