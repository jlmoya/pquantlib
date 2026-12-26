"""CVAIRS sample: what the default risk of the counterparty takes off the fair rate of interest-rate swaps.

The table is the second one of "A Formula for Interest Rate Swaps Valuation under Counterparty Risk in presence of Netting
Agreements", Damiano Brigo and Massimo Masetti, May 4, 2005. The paper shows the corrections without their sign.

# C++ parity: Examples/CVAIRS/CVAIRS.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Final

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.cva_swap_engine import CounterpartyAdjSwapEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import InterpolatedHazardRateCurve
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

# years, and rate without the default risk of the counterparty
_SWAPS: Final = ((5, 0.03249), (10, 0.04074), (15, 0.04463), (20, 0.04675), (25, 0.04775), (30, 0.04811))

_DEFAULT_TENORS_IN_MONTHS: Final = (0, 12, 36, 60, 84, 120, 180, 240, 300, 360)

# hazard rates at these tenors, and recovery rate, of a low, a medium and a high risk
_RISKS: Final = (
    ((0.0036, 0.0036, 0.0065, 0.0099, 0.0111, 0.0177, 0.0177, 0.0177, 0.0177, 0.0177), 0.40),
    ((0.0202, 0.0202, 0.0231, 0.0266, 0.0278, 0.0349, 0.0349, 0.0349, 0.0349, 0.0349), 0.35),
    ((0.0534, 0.0534, 0.0564, 0.0600, 0.0614, 0.0696, 0.0696, 0.0696, 0.0696, 0.0696), 0.30),
)

_BLACK_VOLATILITY: Final = 0.15


def run() -> None:
    print()
    calendar = TARGET()
    todays_date = calendar.adjust(Date.from_ymd(10, Month.March, 2004))
    ObservableSettings().evaluation_date = todays_date

    day_counter = ActualActual(Convention.ISDA)
    curve = PiecewiseYieldCurve(
        traits=Discount,
        reference_date=None,
        settlement_days=2,
        calendar=calendar,
        instruments=[
            SwapRateHelper(
                SimpleQuote(rate),
                Period(years, TimeUnit.Years),
                calendar,
                Frequency.Quarterly,
                BusinessDayConvention.ModifiedFollowing,
                day_counter,
                Euribor.three_months(),
            )
            for years, rate in _SWAPS
        ],
        day_counter=day_counter,
        interpolator=LogLinearInterpolation,
    )
    curve.enable_extrapolation()

    default_dates = [calendar.advance(todays_date, n, TimeUnit.Months) for n in _DEFAULT_TENORS_IN_MONTHS]
    risky_engines: list[CounterpartyAdjSwapEngine] = []
    for hazard_rates, recovery_rate in _RISKS:
        default_curve = InterpolatedHazardRateCurve(default_dates, hazard_rates, Actual360(), calendar)
        default_curve.enable_extrapolation()
        risky_engines.append(CounterpartyAdjSwapEngine(curve, _BLACK_VOLATILITY, default_curve, recovery_rate))
    risk_free_engine = DiscountingSwapEngine(curve)

    index = Euribor.three_months(curve)
    print("-- Correction in the contract fix rate in bp --")
    for years, rate in _SWAPS:
        swap = (
            MakeVanillaSwap(Period(years, TimeUnit.Years), index)
            .with_fixed_rate(rate)
            .with_settlement_days(2)
            .with_fixed_leg_day_count(day_counter)
            .with_fixed_leg_tenor(Period.from_frequency(Frequency.Quarterly))
            .with_fixed_leg_convention(BusinessDayConvention.ModifiedFollowing)
            .with_fixed_leg_termination_date_convention(BusinessDayConvention.ModifiedFollowing)
            .with_fixed_leg_calendar(calendar)
            .with_floating_leg_calendar(calendar)
            .with_nominal(100.0)
            .with_type(SwapType.Payer)
            .build()
        )
        swap.set_pricing_engine(risk_free_engine)
        # the rate that the curve was made from
        fair_rate = swap.fair_rate()
        row = f"{years:4}   | {100.0 * fair_rate:.3f} %  "
        for engine in risky_engines:
            swap.set_pricing_engine(engine)
            row += f" | {10000.0 * (swap.fair_rate() - fair_rate):6.2f}"
        print(row)
    print()


if __name__ == "__main__":
    run()
