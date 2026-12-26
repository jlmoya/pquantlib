"""CDS sample: hazard rates from credit default swaps, and two examples of the ISDA model.

# C++ parity: Examples/CDS/CDS.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Any, Final

from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, PricingModel, ProtectionSide
from pquantlib.math import ieee
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.isda_cds_engine import (
    AccrualBias,
    ForwardsInCouponPeriod,
    IsdaCdsEngine,
    NumericalFix,
)
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import rate

# months and rate of deposits, years and rate of swaps
_DEPOSITS_2014: Final = (
    *((1, 0.000060), (2, 0.000450), (3, 0.000810)),
    *((6, 0.001840), (9, 0.002560), (12, 0.003370)),
)
_SWAPS_2014: Final = (
    *((2, 0.002230), (3, 0.002760), (4, 0.003530), (5, 0.004520), (6, 0.005720)),
    *((7, 0.007050), (8, 0.008420), (9, 0.009720), (10, 0.010900)),
    *((12, 0.012870), (15, 0.014970), (20, 0.017000), (30, 0.018210)),
)
_DEPOSITS_2011: Final = (
    *((1, 0.00445), (2, 0.00949), (3, 0.01234)),
    *((6, 0.01776), (9, 0.01935), (12, 0.02084)),
)
_SWAPS_2011: Final = (
    *((2, 0.01652), (3, 0.02018), (4, 0.02303), (5, 0.02525), (6, 0.02696)),
    *((7, 0.02825), (8, 0.02931), (9, 0.03017), (10, 0.03092), (11, 0.03160)),
    *((12, 0.03231), (15, 0.03367), (20, 0.03419), (25, 0.03411), (30, 0.03412)),
)


def example_1() -> None:
    """Flat spreads of 150 basis points and a recovery rate of 50%: a flat hazard rate of 3%.

    The case is on page 32 of "Guide to Exotic Credit Derivatives" of Lehman Brothers: the probability to survive is
    97.04% for one year and 94.18% for two.
    """
    print()
    calendar = TARGET()
    todays_date = calendar.adjust(Date.from_ymd(15, Month.May, 2007))
    ObservableSettings().evaluation_date = todays_date
    risk_free_curve = FlatForward(todays_date, SimpleQuote(0.01), Actual365Fixed())

    settlement_days = 1
    recovery_rate = 0.5
    quoted_spread = 0.0150
    tenors = (
        ("3M", Period(3, TimeUnit.Months)),
        ("6M", Period(6, TimeUnit.Months)),
        ("1Y", Period(1, TimeUnit.Years)),
        ("2Y", Period(2, TimeUnit.Years)),
    )
    settlement_date = calendar.advance(todays_date, settlement_days, TimeUnit.Days)

    hazard_rate_structure = PiecewiseDefaultCurve(
        HazardRate,
        todays_date,
        [
            SpreadCdsHelper(
                SimpleQuote(quoted_spread),
                tenor,
                settlement_days,
                calendar,
                Frequency.Quarterly,
                BusinessDayConvention.Following,
                DateGeneration.TwentiethIMM,
                Actual365Fixed(),
                recovery_rate,
                risk_free_curve,
            )
            for _, tenor in tenors
        ],
        Actual365Fixed(),
        interpolator=BackwardFlat(),
    )

    print("Calibrated hazard rate values: ")
    for d, hazard_rate in hazard_rate_structure.nodes():
        print(f"hazard rate on {d} is {hazard_rate:g}")
    print()

    print("Some survival probability values: ")
    for years, expected in ((1, 0.9704), (2, 0.9418)):
        survival = hazard_rate_structure.survival_probability(todays_date + Period(years, TimeUnit.Years))
        print(f"{years}Y survival probability: {rate(survival)}")
        print(f"               expected: {rate(expected)}")
    print()
    print()

    print("Repricing of quoted CDSs employed for calibration: ")
    engine = MidPointCdsEngine(hazard_rate_structure, recovery_rate, risk_free_curve)
    for name, tenor in tenors:
        schedule = (
            MakeSchedule()
            .from_date(settlement_date)
            .to(calendar.adjust(settlement_date + tenor, BusinessDayConvention.Following))
            .with_frequency(Frequency.Quarterly)
            .with_calendar(calendar)
            .with_termination_date_convention(BusinessDayConvention.Unadjusted)
            .with_rule(DateGeneration.TwentiethIMM)
            .build()
        )
        cds = CreditDefaultSwap(
            ProtectionSide.Seller,
            1000000.0,
            quoted_spread,
            schedule,
            BusinessDayConvention.Following,
            Actual365Fixed(),
        )
        cds.set_pricing_engine(engine)
        print(f"{name} fair spread: {rate(cds.fair_spread())}")
        print(f"   NPV:         {cds.npv():g}")
        print(f"   default leg: {cds.default_leg_npv():g}")
        print(f"   coupon leg:  {cds.coupon_leg_npv():g}")
        print()
    print()
    print()


def _isda_rate_helpers(
    calendar: Calendar,
    index: IborIndex,
    deposits: tuple[tuple[int, float], ...],
    swaps: tuple[tuple[int, float], ...],
) -> list[BootstrapHelper[Any]]:
    helpers: list[BootstrapHelper[Any]] = [
        DepositRateHelper(
            quote,
            Period(months, TimeUnit.Months),
            2,
            calendar,
            BusinessDayConvention.ModifiedFollowing,
            False,
            Actual360(),
        )
        for months, quote in deposits
    ]
    helpers += [
        SwapRateHelper(
            quote,
            Period(years, TimeUnit.Years),
            calendar,
            Frequency.Annual,
            BusinessDayConvention.ModifiedFollowing,
            Thirty360(Convention.BondBasis),
            index,
        )
        for years, quote in swaps
    ]
    return helpers


def _isda_rate_curve(helpers: list[BootstrapHelper[Any]]) -> PiecewiseYieldCurve:
    curve = PiecewiseYieldCurve(
        Discount,
        None,
        helpers,
        Actual365Fixed(),
        WeekendsOnly(),
        LogLinear(),
        settlement_days=0,
    )
    curve.enable_extrapolation()
    return curve


def _isda_cds_helper(spread: float, tenor: Period, rate_curve: YieldTermStructure) -> SpreadCdsHelper:
    return SpreadCdsHelper(
        spread,
        tenor,
        1,
        WeekendsOnly(),
        Frequency.Quarterly,
        BusinessDayConvention.Following,
        DateGeneration.CDS,
        Actual360(),
        0.4,
        rate_curve,
        last_period_day_counter=Actual360(True),
        model=PricingModel.ISDA,
    )


def _isda_credit_curve(helpers: list[SpreadCdsHelper]) -> PiecewiseDefaultCurve:
    return PiecewiseDefaultCurve(
        SurvivalProbability,
        None,
        helpers,
        Actual365Fixed(),
        WeekendsOnly(),
        LogLinear(),
        settlement_days=0,
    )


def example_2() -> None:
    """A swap priced with the ISDA engine, and a credit curve from one spread."""
    todays_date = Date.from_ymd(25, Month.September, 2014)
    ObservableSettings().evaluation_date = todays_date
    cds_schedule = (
        MakeSchedule()
        .from_date(todays_date)
        .to(TARGET().adjust(todays_date + Period(2, TimeUnit.Years), BusinessDayConvention.Following))
        .with_frequency(Frequency.Quarterly)
        .with_calendar(WeekendsOnly())
        .with_convention(BusinessDayConvention.ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention.ModifiedFollowing)
        .with_rule(DateGeneration.CDS)
        .build()
    )
    for d in cds_schedule:
        print(d)

    ObservableSettings().evaluation_date = Date.from_ymd(21, Month.October, 2014)
    # The index has no fixing, as the specification of ISDA demands.
    rate_helpers = _isda_rate_helpers(TARGET(), Euribor.six_months(), _DEPOSITS_2014, _SWAPS_2014)
    rate_curve = _isda_rate_curve(rate_helpers)
    print("ISDA rate curve: ")
    for helper in rate_helpers:
        d = helper.latest_date()
        zero_rate = rate_curve.zero_rate(
            d, Compounding.Continuous, result_day_counter=Actual365Fixed()
        ).rate()
        print(f"{d}\t{zero_rate:g}\t{rate_curve.discount(d):g}")

    trade = CreditDefaultSwap(
        ProtectionSide.Buyer,
        100000000.0,
        0.01,
        Schedule.from_rule(
            Date.from_ymd(22, Month.September, 2014),
            Date.from_ymd(20, Month.December, 2019),
            Period(3, TimeUnit.Months),
            WeekendsOnly(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Unadjusted,
            DateGeneration.CDS,
            False,
        ),
        BusinessDayConvention.Following,
        Actual360(),
        protection_start=Date.from_ymd(22, Month.October, 2014),
        last_period_day_counter=Actual360(True),
    )
    coupon = trade.coupons()[0]
    assert isinstance(coupon, FixedRateCoupon)
    print(
        f"first period = {coupon.accrual_start_date()} to {coupon.accrual_end_date()}"
        f" accrued amount = {coupon.accrued_amount(Date.from_ymd(24, Month.October, 2014)):g}"
    )
    trade.set_pricing_engine(
        IsdaCdsEngine(
            FlatHazardRate.with_settlement_days(0, WeekendsOnly(), 0.016739207493630, Actual365Fixed()),
            0.4,
            rate_curve,
            False,
            NumericalFix.Taylor,
            AccrualBias.NoBias,
            ForwardsInCouponPeriod.Piecewise,
        )
    )
    print(f"reference trade NPV = {trade.npv():g}")

    cds_helper = _isda_cds_helper(
        0.00672658551, Period(4, TimeUnit.Years) + Period(6, TimeUnit.Months), rate_curve
    )
    credit_curve = _isda_credit_curve([cds_helper])
    print("ISDA credit curve: ")
    d = cds_helper.latest_date()
    default = credit_curve.default_probability(d)
    t = credit_curve.time_from_reference(d)
    print(f"{d};{default:g};{1.0 - default:g};{-ieee.log(1.0 - default) / t:g}")


def example_3() -> None:
    """The example of appendix E of "The Pricing and Risk Management of Credit Default Swaps", OpenGamma."""
    ObservableSettings().evaluation_date = Date.from_ymd(13, Month.June, 2011)
    index = IborIndex(
        "IsdaIbor",
        Period(6, TimeUnit.Months),
        2,
        EURCurrency(),
        WeekendsOnly(),
        BusinessDayConvention.ModifiedFollowing,
        False,
        Actual360(),
    )
    rate_helpers = _isda_rate_helpers(WeekendsOnly(), index, _DEPOSITS_2011, _SWAPS_2011)
    rate_curve = _isda_rate_curve(rate_helpers)
    cds_helpers = [
        _isda_cds_helper(spread, tenor, rate_curve)
        for tenor, spread in (
            (Period(6, TimeUnit.Months), 0.007927),
            (Period(1, TimeUnit.Years), 0.007927),
            (Period(3, TimeUnit.Years), 0.012239),
            (Period(5, TimeUnit.Years), 0.016979),
            (Period(7, TimeUnit.Years), 0.019271),
            (Period(10, TimeUnit.Years), 0.020860),
        )
    ]
    credit_curve = _isda_credit_curve(cds_helpers)

    print("ISDA yield curve:")
    print("date;time;zeroyield")
    for helper in rate_helpers:
        d = helper.latest_date()
        zero_rate = rate_curve.zero_rate(
            d, Compounding.Continuous, result_day_counter=Actual365Fixed()
        ).rate()
        print(f"{d};{rate_curve.time_from_reference(d):g};{zero_rate:g}")
    print("ISDA credit curve:")
    print("date;time;survivalprob")
    for helper in cds_helpers:
        d = helper.latest_date()
        print(f"{d};{credit_curve.time_from_reference(d):g};{credit_curve.survival_probability(d):g}")


def run() -> None:
    for number, example in enumerate((example_1, example_2, example_3), start=1):
        print(f"***** Running example #{number} *****")
        example()


if __name__ == "__main__":
    run()
