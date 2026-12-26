"""Inflation indexes, the zero and the year-on-year inflation curve, and lagged fixings.

``testZeroBpsYoYInflationSwapFairRateAndSpread`` and ``testExpiredYoYInflationSwapFairRateAndSpread`` are in
``tests/instruments/test_year_on_year_inflation_swap_cpp.py``.

# C++ parity: test-suite/inflation.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.au_cpi import AUCPI
from pquantlib.indexes.inflation.cpi import CPI
from pquantlib.indexes.inflation.eu_hicp import EUHICP, EUHICPXT, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import (
    YoYInflationIndex,
    ZeroInflationIndex,
    inflation_period,
)
from pquantlib.indexes.inflation.uk_hicp import UKHICP
from pquantlib.indexes.inflation.uk_rpi import UKRPI, YYUKRPI
from pquantlib.indexes.inflation.us_cpi import USCPI
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.piecewise_yoy_inflation_curve import PiecewiseYoYInflationCurve
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.termstructures.inflation.zero_inflation_term_structure import ZeroInflationTermStructure
from pquantlib.termstructures.inflation.zero_inflation_traits import ZeroInflationTraits
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date
from tests.cpp_suite.utilities import Flag

_JAN, _FEB, _MAR, _APR = Month.January, Month.February, Month.March, Month.April
_MAY, _JUN, _JUL, _AUG = Month.May, Month.June, Month.July, Month.August
_NOV, _DEC = Month.November, Month.December
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_BOND_BASIS = Thirty360(Convention.BondBasis)
_BASIS_POINT = 1.0e-4
_NO_CURVE = "empty Handle"


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


# fmt: off
_RPI = [
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0,
    192.2, 192.2, 192.6, 193.1, 193.3, 193.6,
    194.1, 193.4, 194.2, 195.0, 196.5, 197.7,
    198.5, 198.5, 199.2, 200.1, 200.4, 201.1,
    202.7, 201.6, 203.1, 204.4, 205.4, 206.2,
    207.3,
]
_ZC_DATA = [
    (date(13, _AUG, 2008), 2.93), (date(13, _AUG, 2009), 2.95), (date(13, _AUG, 2010), 2.965),
    (date(15, _AUG, 2011), 2.98), (date(13, _AUG, 2012), 3.0), (date(13, _AUG, 2014), 3.06),
    (date(13, _AUG, 2017), 3.175), (date(13, _AUG, 2019), 3.243), (date(15, _AUG, 2022), 3.293),
    (date(14, _AUG, 2027), 3.338), (date(13, _AUG, 2032), 3.348), (date(15, _AUG, 2037), 3.348),
    (date(13, _AUG, 2047), 3.308), (date(13, _AUG, 2057), 3.228),
]
# Some dates are on holidays, but the payment calendar rolls them.
_YY_DATA = [
    (date(13, _AUG, 2008), 2.95), (date(13, _AUG, 2009), 2.95), (date(13, _AUG, 2010), 2.93),
    (date(15, _AUG, 2011), 2.955), (date(13, _AUG, 2012), 2.945), (date(13, _AUG, 2013), 2.985),
    (date(13, _AUG, 2014), 3.01), (date(13, _AUG, 2015), 3.035), (date(13, _AUG, 2016), 3.055),
    (date(13, _AUG, 2017), 3.075), (date(13, _AUG, 2019), 3.105), (date(15, _AUG, 2022), 3.135),
    (date(13, _AUG, 2027), 3.155), (date(13, _AUG, 2032), 3.145), (date(13, _AUG, 2037), 3.145),
]
_SEASONALITY = [
    1.003245, 1.000000, 0.999715, 1.000495, 1.000929, 0.998687,
    0.995949, 0.994682, 0.995949, 1.000519, 1.003705, 1.004186,
]
# fmt: on


def _nominal_curve() -> FlatForward:
    return FlatForward.from_rate(date(13, _AUG, 2007), 0.05, Actual360())


def _set_date_2007() -> Date:
    today = UnitedKingdom().adjust(date(13, _AUG, 2007))
    set_evaluation_date(today)
    return today


def _monthly_schedule(to: Date) -> Schedule:
    return MakeSchedule().from_date(date(1, _JAN, 2005)).to(to).with_frequency(Frequency.Monthly).build()


def _adjusted_schedule(to: Date) -> Schedule:
    """Unlike the other one it is generated from its end and starts with two dates in January 2005."""
    return (
        MakeSchedule()
        .from_date(date(1, _JAN, 2005))
        .to(to)
        .with_tenor(_months(1))
        .with_calendar(UnitedKingdom())
        .with_convention(_MODIFIED)
        .build()
    )


def _add_fixings(index: ZeroInflationIndex, schedule: Schedule, fixings: Sequence[float]) -> None:
    for i, fixing in enumerate(fixings):
        index.add_fixing(schedule[i], fixing)


def _yearly_schedule(from_: Date, to: Date) -> Schedule:
    return (
        MakeSchedule()
        .from_date(from_)
        .to(to)
        .with_convention(BusinessDayConvention.Unadjusted)
        .with_calendar(UnitedKingdom())
        .with_tenor(_years(1))
        .backwards()
        .build()
    )


def _zero_helpers(index: ZeroInflationIndex) -> list[ZeroCouponInflationSwapHelper]:
    return [
        ZeroCouponInflationSwapHelper(
            SimpleQuote(rate / 100.0), _months(3), maturity, UnitedKingdom(), _MODIFIED, _BOND_BASIS, index, CPI.Flat
        )
        for maturity, rate in _ZC_DATA
    ]


def _yoy_helpers(index: YoYInflationIndex, nominal: FlatForward) -> list[YearOnYearInflationSwapHelper]:
    return [
        YearOnYearInflationSwapHelper(
            SimpleQuote(rate / 100.0),
            _months(2),
            maturity,
            UnitedKingdom(),
            _MODIFIED,
            _BOND_BASIS,
            index,
            CPI.Flat,
            nominal,
        )
        for maturity, rate in _YY_DATA
    ]


# Zero inflation: index, term structure and swaps


def test_zero_index() -> None:
    with Checks() as check:
        for index, name in ((EUHICP(), "EU HICP"), (UKRPI(), "UK RPI"), (UKHICP(), "UK HICP")):
            check.equal(index.name(), name)
            check.equal(index.frequency(), Frequency.Monthly, name)
            check.equal(index.revised(), False, name)
            check.equal(index.availability_lag(), _months(1), name)

        evaluation_date = _set_date_2007()
        to = date(1, _AUG, 2007)
        rpi_schedule = _monthly_schedule(to)
        fixings = [*_RPI, 206.1]
        iir = UKRPI()
        _add_fixings(iir, rpi_schedule, fixings)
        check.equal(iir.last_fixing_date(), to)

        monthly = iir.frequency()
        today_minus_lag, _ = inflation_period(evaluation_date - iir.availability_lag(), monthly)
        # The last value is not yet available and there is no curve to forecast it.
        for i in range(len(rpi_schedule) - 1):
            start, end = inflation_period(rpi_schedule[i], monthly)
            d = start
            while d <= end:
                if d < inflation_period(today_minus_lag, monthly)[0]:
                    check.close(iir.fixing(d), fixings[i], 1.0e-8, "constant within a period", d)
                d += 1

        aucpi = AUCPI(Frequency.Quarterly, False)
        aucpi.add_fixing(date(15, _DEC, 2007), 100.0)
        check.equal(aucpi.last_fixing_date(), date(1, Month.October, 2007), "quarterly AU CPI")


def test_zero_term_structure() -> None:
    calendar = UnitedKingdom()
    evaluation_date = _set_date_2007()
    ii = UKRPI()
    _add_fixings(ii, _monthly_schedule(date(1, _JUL, 2007)), _RPI)

    observation_lag = _months(3)
    helpers = _zero_helpers(ii)
    first_cash_flow = helpers[0].swap().inflation_leg()[0]
    assert isinstance(first_cash_flow, ZeroInflationCashFlow)
    assert first_cash_flow.fixing_date() == date(13, _MAY, 2008)

    curve = PiecewiseZeroInflationCurve(
        evaluation_date, ii.last_fixing_date(), Frequency.Monthly, _BOND_BASIS, helpers
    )
    eps = 1.0e-7
    engine = DiscountingSwapEngine(_nominal_curve())
    ii = UKRPI(curve)

    def swap(maturity: Date, rate: float) -> ZeroCouponInflationSwap:
        result = ZeroCouponInflationSwap(
            type_=SwapType.Payer,
            nominal=1000000.0,
            start_date=evaluation_date,
            maturity=maturity,
            fix_calendar=calendar,
            fix_convention=_MODIFIED,
            day_counter=_BOND_BASIS,
            fixed_rate=rate,
            index=ii,
            observation_lag=observation_lag,
            observation_interpolation=CPI.Flat,
        )
        result.set_pricing_engine(engine)
        return result

    with Checks() as check:
        for maturity, rate in _ZC_DATA:
            nzcis = swap(maturity, rate / 100.0)
            check.that(abs(nzcis.npv()) < eps, "NPV", nzcis.npv(), maturity)
            bumped = swap(maturity, rate / 100.0 + _BASIS_POINT)
            expected = bumped.leg_npv(0) - nzcis.leg_npv(0)
            check.that(abs(nzcis.fixed_leg_bps() - expected) < eps, "BPS", nzcis.fixed_leg_bps(), expected, maturity)

        # The index is not interpolated.
        test_index = (
            MakeSchedule()
            .from_date(curve.reference_date())
            .to(curve.max_date() - _months(1))  # a bit of margin for adjustments
            .with_tenor(_months(1))
            .with_calendar(calendar)
            .with_convention(_MODIFIED)
            .build()
        )
        bd = curve.base_date()
        bf = ii.fixing(bd)
        for d in test_index.dates:
            z = curve.zero_rate(d)
            t = curve.day_counter().year_fraction(bd, inflation_period(d, ii.frequency())[0])
            calc = ii.fixing(d, False) if t <= 0 else bf * (1 + z) ** t
            check.close(ii.fixing(d, True), calc, eps, "forecast", d)

        # With a seasonality the curve is calculated again and still reprices the swaps.
        next_base_date = inflation_period(curve.base_date(), ii.frequency())[1]
        curve.set_seasonality(
            MultiplicativePriceSeasonality(
                date(31, _JAN, next_base_date.year()), Frequency.Monthly, _SEASONALITY
            )
        )
        for maturity, rate in _ZC_DATA:
            npv = swap(maturity, rate / 100.0).npv()
            check.that(abs(npv) < eps, "NPV with seasonality", npv, maturity)


def test_zero_term_structure_lazy_base_date() -> None:
    """The curve asks for the last fixing date only when it is calculated."""
    calendar = UnitedKingdom()
    evaluation_date = _set_date_2007()
    ii = UKRPI()
    # The quotes have no value yet, as if there were no market data when the curve is made.
    quotes = [SimpleQuote() for _ in _ZC_DATA]
    helpers = [
        ZeroCouponInflationSwapHelper(
            quote, _months(3), maturity, calendar, _MODIFIED, _BOND_BASIS, ii, CPI.Flat
        )
        for quote, (maturity, _) in zip(quotes, _ZC_DATA, strict=True)
    ]
    curve_lazy = PiecewiseZeroInflationCurve(
        evaluation_date, ii.last_fixing_date, Frequency.Monthly, _BOND_BASIS, helpers
    )
    for quote, (_, rate) in zip(quotes, _ZC_DATA, strict=True):
        quote.set_value(rate / 100.0)
    _add_fixings(ii, _monthly_schedule(date(1, _JUL, 2007)), _RPI)

    curve = PiecewiseZeroInflationCurve(
        evaluation_date, ii.last_fixing_date(), Frequency.Monthly, _BOND_BASIS, helpers
    )
    assert curve_lazy.base_date() == curve.base_date()
    assert curve_lazy.nodes() == curve.nodes()


def _check_seasonality(curve: ZeroInflationTermStructure, ii: ZeroInflationIndex) -> None:
    assert not curve.has_seasonality()
    tolerance = 1e-12
    true_base_date = inflation_period(curve.base_date(), ii.frequency())[1]
    seasonality_base_date = date(31, _JAN, true_base_date.year())
    fixing_dates = [date(14, _JAN, 2013) + _months(i) for i in range(12)]

    def fixings() -> list[float]:
        return [ii.fixing(d, True) for d in fixing_dates]

    def seasonality(factors: Sequence[float]) -> MultiplicativePriceSeasonality:
        return MultiplicativePriceSeasonality(seasonality_base_date, Frequency.Monthly, factors)

    without = fixings()
    curve.set_seasonality(seasonality([1.0] * 12))
    with_ones = fixings()

    # I_SA(t) = I_NSA(t) * S(t) / S(t_b)
    base = _SEASONALITY[curve.base_date().month() - 1]
    expected = [fixing * factor / base for fixing, factor in zip(fixings(), _SEASONALITY, strict=True)]
    curve.set_seasonality(seasonality(_SEASONALITY))
    with_factors = fixings()

    curve.set_seasonality(None)
    unset = fixings()

    with Checks() as check:
        for i, d in enumerate(fixing_dates):
            check.close(with_ones[i], without[i], tolerance, "factors of 1", d)
            check.close(with_factors[i], expected[i], tolerance, "other factors", d)
            check.close(unset[i], without[i], tolerance, "seasonality removed", d)


def test_seasonality_correction() -> None:
    evaluation_date = _set_date_2007()
    _add_fixings(UKRPI(), _adjusted_schedule(date(13, _AUG, 2007)), _RPI)

    years = (2007, 2008, 2009, 2010, 2011, 2012, 2014, 2017, 2019, 2022, 2027, 2032, 2037, 2047, 2057)
    # fmt: off
    rates = [
        0.0293, 0.0293, 0.0295, 0.02965, 0.0298, 0.03, 0.0306, 0.03175,
        0.03243, 0.03293, 0.03338, 0.03348, 0.03348, 0.03308, 0.03228,
    ]
    # fmt: on
    curve = InterpolatedZeroInflationCurve(
        evaluation_date, [date(1, _JUN, year) for year in years], rates, Frequency.Monthly, _BOND_BASIS
    )
    _check_seasonality(curve, UKRPI(curve))


def test_zero_index_future_fixing() -> None:
    euhicp = EUHICP()  # without a curve it cannot forecast
    set_evaluation_date(date(10, _APR, 2024))
    # The last available fixing is that of February.
    euhicp.add_fixing(date(1, _DEC, 2023), 100.0)
    euhicp.add_fixing(date(1, _JAN, 2024), 100.1)
    euhicp.add_fixing(date(1, _FEB, 2024), 100.2)
    assert abs(euhicp.fixing(date(1, _FEB, 2024)) - 100.2) <= 1e-12
    with pytest.raises(LibraryException, match=_NO_CURVE):
        euhicp.fixing(date(1, _MAR, 2024))

    # March works once it is published.
    euhicp.add_fixing(date(1, _MAR, 2024), 100.3)
    assert abs(euhicp.fixing(date(1, _MAR, 2024)) - 100.3) <= 1e-12

    # April is a forecast, even if it is stored.
    with pytest.raises(LibraryException, match=_NO_CURVE):
        euhicp.fixing(date(1, _APR, 2024))
    euhicp.add_fixing(date(1, _APR, 2024), 100.4)
    with pytest.raises(LibraryException, match=_NO_CURVE):
        euhicp.fixing(date(1, _APR, 2024))


def test_interpolated_zero_term_structure() -> None:
    today = date(27, _JAN, 2022)
    set_evaluation_date(today)
    dates = [
        date(1, _DEC, 2021),
        today + 7,
        today + 14,
        *(today + _months(n) for n in (1, 2, 3, 6)),
        *(today + _years(n) for n in (1, 2, 5, 10)),
    ]
    rates = [0.01, 0.01, 0.011, 0.012, 0.013, 0.015, 0.018, 0.02, 0.025, 0.03, 0.03]
    curve = InterpolatedZeroInflationCurve(today, dates, rates, Frequency.Monthly, Actual360())
    assert [d for d, _ in curve.nodes()] == dates


# Year-on-year inflation: index, term structure and swaps


def _check_yoy_index(index: YoYInflationIndex, name: str, ratio: bool) -> None:
    with pytest.warns(DeprecationWarning, match="Indexes no longer interpolate"):
        interpolated = index.interpolated()  # pyright: ignore[reportDeprecated]
    with Checks() as check:
        check.equal(index.name(), name)
        check.equal(index.frequency(), Frequency.Monthly, "frequency")
        check.equal(index.revised(), False, "revised")
        check.equal(interpolated, False, "interpolated")
        check.equal(index.ratio(), ratio, "ratio")
        check.equal(index.availability_lag(), _months(1), "availability lag")


def test_quoted_yy_index() -> None:
    _check_yoy_index(YYUKRPI(), "UK YY_RPI", ratio=False)


def test_quoted_yy_index_future_fixing() -> None:
    quoted = YYEUHICP()  # without a curve it cannot forecast
    set_evaluation_date(date(10, _APR, 2024))
    quoted.add_fixing(date(1, _DEC, 2023), 100.0)
    quoted.add_fixing(date(1, _JAN, 2024), 100.1)
    quoted.add_fixing(date(1, _FEB, 2024), 100.2)
    assert quoted.last_fixing_date() == date(1, _FEB, 2024)
    quoted.fixing(date(15, _JAN, 2024))
    quoted.fixing(date(15, _FEB, 2024))

    quoted.add_fixing(date(1, _MAR, 2024), 100.3)
    assert quoted.last_fixing_date() == date(1, _MAR, 2024)
    quoted.fixing(date(15, _FEB, 2024))

    # April cannot be available now, even if it is stored.
    quoted.add_fixing(date(1, _APR, 2024), 100.4)
    with pytest.raises(LibraryException, match=_NO_CURVE):
        quoted.fixing(date(1, _APR, 2024))


def test_ratio_yy_index() -> None:
    ukrpi = UKRPI()
    _check_yoy_index(YoYInflationIndex.from_underlying(ukrpi), "UK YYR_RPI", ratio=True)

    evaluation_date = _set_date_2007()
    rpi_schedule = _adjusted_schedule(date(13, _AUG, 2007))
    _add_fixings(ukrpi, rpi_schedule, _RPI)
    iir = YoYInflationIndex.from_underlying(ukrpi)
    monthly = iir.frequency()
    _, end_of_period = inflation_period(evaluation_date - iir.availability_lag(), monthly)
    today_minus_lag = end_of_period + 1 - Period.from_frequency(monthly) * 2

    with Checks() as check:
        for i in range(13, len(rpi_schedule)):
            start, end = inflation_period(rpi_schedule[i], monthly)
            d = start
            while d <= end:
                if d < today_minus_lag:
                    expected = _RPI[i] / _RPI[i - 12] - 1.0
                    calculated = iir.fixing(d)
                    check.that(abs(calculated - expected) < 1.0e-8, d, calculated, expected)
                d += 1


def test_ratio_yy_index_future_fixing() -> None:
    euhicp = EUHICP()
    ratio = YoYInflationIndex.from_underlying(euhicp)  # without a curve it cannot forecast
    set_evaluation_date(date(10, _APR, 2024))
    euhicp.add_fixing(date(1, _DEC, 2022), 98.0)
    euhicp.add_fixing(date(1, _JAN, 2023), 98.1)
    euhicp.add_fixing(date(1, _FEB, 2023), 98.2)
    euhicp.add_fixing(date(1, _MAR, 2023), 98.3)
    euhicp.add_fixing(date(1, _DEC, 2023), 100.0)
    euhicp.add_fixing(date(1, _JAN, 2024), 100.1)
    euhicp.add_fixing(date(1, _FEB, 2024), 100.2)
    assert ratio.last_fixing_date() == date(1, _FEB, 2024)
    ratio.fixing(date(15, _JAN, 2024))
    ratio.fixing(date(15, _FEB, 2024))

    euhicp.add_fixing(date(1, _MAR, 2024), 100.3)
    assert ratio.last_fixing_date() == date(1, _MAR, 2024)
    ratio.fixing(date(15, _FEB, 2024))

    # April cannot be available now, even if it is stored.
    euhicp.add_fixing(date(1, _APR, 2024), 100.4)
    with pytest.raises(LibraryException, match=_NO_CURVE):
        ratio.fixing(date(1, _APR, 2024))


def test_yy_term_structure() -> None:
    evaluation_date = _set_date_2007()
    rpi = UKRPI()
    iir = YoYInflationIndex.from_underlying(rpi)
    _add_fixings(rpi, _adjusted_schedule(date(1, _JUL, 2007)), _RPI)
    nominal = _nominal_curve()

    helpers = _yoy_helpers(iir, nominal)
    first_cash_flow = helpers[0].swap().yoy_leg()[0]
    assert isinstance(first_cash_flow, YoYInflationCoupon)
    assert first_cash_flow.fixing_date() == date(13, _JUN, 2008)

    curve = PiecewiseYoYInflationCurve(
        evaluation_date, rpi.last_fixing_date(), _YY_DATA[0][1] / 100.0, iir.frequency(), _BOND_BASIS, helpers
    )
    engine = DiscountingSwapEngine(nominal)
    iir = YoYInflationIndex.from_underlying(rpi, ts=curve)

    def swap(from_: Date, to: Date, rate: float) -> YearOnYearInflationSwap:
        schedule = _yearly_schedule(from_, to)
        result = YearOnYearInflationSwap(
            type_=SwapType.Payer,
            nominal=1000000.0,
            fixed_schedule=schedule,
            fixed_rate=rate,
            fixed_day_count=_BOND_BASIS,
            yoy_schedule=schedule,
            yoy_index=iir,
            observation_lag=_months(2),
            interpolation=CPI.Flat,
            spread=0.0,
            yoy_day_count=_BOND_BASIS,
            payment_calendar=UnitedKingdom(),
        )
        result.set_pricing_engine(engine)
        return result

    with Checks() as check:
        for maturity, rate in _YY_DATA[1:]:
            npv = swap(nominal.reference_date(), maturity, rate / 100.0).npv()
            check.that(abs(npv) < 0.000001, "fresh swap", maturity, npv)

        maturity, rate = _YY_DATA[3]
        for k in range(14):
            aged = swap(nominal.reference_date() - _months(k), maturity - _months(k), rate / 100.0)
            check.that(abs(aged.npv()) < 20000.0, "aged by", k, "months", aged.npv())


def test_period() -> None:
    lengths = {
        Frequency.Monthly: 1,
        Frequency.Quarterly: 3,
        Frequency.Semiannual: 6,
        Frequency.Annual: 12,
    }
    with Checks() as check:
        for year in range(1950, 2051):
            days = [0, 31, 29 if Date.is_leap(year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            for month in range(1, 13):
                for frequency, length in lengths.items():
                    first = month - (month - 1) % length
                    last = first + length - 1
                    check.equal(
                        inflation_period(date(1, Month(month), year), frequency),
                        (date(1, Month(first), year), date(days[last], Month(last), year)),
                        frequency,
                        month,
                        year,
                    )


# Lagged fixings


def _uk_rpi_2020(curve: ZeroInflationTermStructure | None = None) -> UKRPI:
    index = UKRPI(curve)
    index.add_fixing(date(1, _NOV, 2020), 293.5)
    index.add_fixing(date(1, _DEC, 2020), 295.4)
    index.add_fixing(date(1, _JAN, 2021), 294.6)
    index.add_fixing(date(1, _FEB, 2021), 296.0)
    index.add_fixing(date(1, _MAR, 2021), 296.9)
    return index


def _yy_uk_rpi_2020() -> YYUKRPI:
    index = YYUKRPI()
    index.add_fixing(date(1, _NOV, 2020), 0.02935)
    index.add_fixing(date(1, _DEC, 2020), 0.02954)
    index.add_fixing(date(1, _JAN, 2021), 0.02946)
    index.add_fixing(date(1, _FEB, 2021), 0.02960)
    index.add_fixing(date(1, _MAR, 2021), 0.02969)
    return index


def _ratio_uk_rpi_2020() -> YoYInflationIndex:
    underlying = _uk_rpi_2020()
    underlying.add_fixing(date(1, _NOV, 2019), 291.0)
    underlying.add_fixing(date(1, _DEC, 2019), 291.9)
    underlying.add_fixing(date(1, _JAN, 2020), 290.6)
    underlying.add_fixing(date(1, _FEB, 2020), 292.0)
    underlying.add_fixing(date(1, _MAR, 2020), 292.6)
    return YoYInflationIndex.from_underlying(underlying)


def test_cpi_flat_interpolation() -> None:
    set_evaluation_date(date(10, _FEB, 2022))
    index = _uk_rpi_2020()
    with Checks() as check:
        for d, expected in (
            (date(10, _FEB, 2021), 293.5),
            (date(12, _MAY, 2021), 296.0),
            (date(25, _JUN, 2021), 296.9),
        ):
            check.close_percent(CPI.lagged_fixing(index, d, _months(3), CPI.Flat), expected, 1e-8, d)


def test_cpi_linear_interpolation() -> None:
    set_evaluation_date(date(10, _FEB, 2022))
    index = _uk_rpi_2020()
    with Checks() as check:
        for d, expected in (
            (date(10, _FEB, 2021), 293.5 * (19 / 28.0) + 295.4 * (9 / 28.0)),
            (date(12, _MAY, 2021), 296.0 * (20 / 31.0) + 296.9 * (11 / 31.0)),
            (date(1, _JUN, 2021), 296.9),  # does not need the fixing of April
        ):
            check.close_percent(CPI.lagged_fixing(index, d, _months(3), CPI.Linear), expected, 1e-8, d)
    with pytest.raises(LibraryException):  # this one needs it
        CPI.lagged_fixing(index, date(25, _JUN, 2021), _months(3), CPI.Linear)


def test_cpi_as_index_interpolation() -> None:
    today = date(10, _FEB, 2022)
    set_evaluation_date(today)
    # AsIndex requires a term structure, even for fixings in the past
    index = _uk_rpi_2020(
        InterpolatedZeroInflationCurve(
            today, [today - _months(3), today + _years(5)], [0.02, 0.02], Frequency.Monthly, Actual360()
        )
    )
    with Checks() as check:
        for d, expected in (
            (date(10, _FEB, 2021), 293.5),
            (date(12, _MAY, 2021), 296.0),
            (date(25, _JUN, 2021), 296.9),
        ):
            check.close_percent(CPI.lagged_fixing(index, d, _months(3), CPI.AsIndex), expected, 1e-8, d)


def test_cpi_yoy_quoted_flat_interpolation() -> None:
    set_evaluation_date(date(10, _FEB, 2022))
    index = _yy_uk_rpi_2020()
    with Checks() as check:
        for d, expected in ((date(10, _FEB, 2021), 0.02935), (date(25, _JUN, 2021), 0.02969)):
            check.close_percent(CPI.lagged_yoy_rate(index, d, _months(3), CPI.Flat), expected, 1e-8, d)


def test_cpi_yoy_quoted_linear_interpolation() -> None:
    set_evaluation_date(date(10, _FEB, 2022))
    index = _yy_uk_rpi_2020()
    with Checks() as check:
        for d, expected in (
            (date(10, _FEB, 2021), 0.02935 * (19 / 28.0) + 0.02954 * (9 / 28.0)),
            (date(12, _MAY, 2021), 0.02960 * (20 / 31.0) + 0.02969 * (11 / 31.0)),
            (date(1, _JUN, 2021), 0.02969),  # does not need the fixing of April
        ):
            check.close_percent(CPI.lagged_yoy_rate(index, d, _months(3), CPI.Linear), expected, 1e-8, d)
    with pytest.raises(LibraryException, match="Missing UK YY_RPI fixing"):
        CPI.lagged_yoy_rate(index, date(25, _JUN, 2021), _months(3), CPI.Linear)


def test_cpi_yoy_ratio_flat_interpolation() -> None:
    set_evaluation_date(date(10, _FEB, 2022))
    index = _ratio_uk_rpi_2020()
    with Checks() as check:
        for d, expected in (
            (date(10, _FEB, 2021), 293.5 / 291.0 - 1),
            (date(25, _JUN, 2021), 296.9 / 292.6 - 1),
        ):
            check.close_percent(CPI.lagged_yoy_rate(index, d, _months(3), CPI.Flat), expected, 1e-8, d)


def test_cpi_yoy_ratio_linear_interpolation() -> None:
    """Interpolate first, then take the ratio."""
    set_evaluation_date(date(10, _FEB, 2022))
    index = _ratio_uk_rpi_2020()
    with Checks() as check:
        for d, expected in (
            (
                date(10, _FEB, 2021),
                (293.5 * (19 / 28.0) + 295.4 * (9 / 28.0)) / (291.0 * (20 / 29.0) + 291.9 * (9 / 29.0)) - 1,
            ),
            (
                date(12, _MAY, 2021),
                (296.0 * (20 / 31.0) + 296.9 * (11 / 31.0)) / (292.0 * (20 / 31.0) + 292.6 * (11 / 31.0)) - 1,
            ),
            (date(1, _JUN, 2021), 296.9 / 292.6 - 1),  # does not need the fixing of April
        ):
            check.close_percent(CPI.lagged_yoy_rate(index, d, _months(3), CPI.Linear), expected, 1e-8, d)
    with pytest.raises(LibraryException, match="Missing UK RPI fixing"):
        CPI.lagged_yoy_rate(index, date(25, _JUN, 2021), _months(3), CPI.Linear)


def test_notifications() -> None:
    today = ObservableSettings().evaluation_date_or_today()

    def curve() -> InterpolatedZeroInflationCurve:
        dates = [today - _months(3), today + _years(5)]
        return InterpolatedZeroInflationCurve(today, dates, [0.02, 0.02], Frequency.Monthly, Actual360())

    index = UKRPI(curve())
    index.add_fixing(inflation_period(today - _months(3), index.frequency())[0], 100.0)
    cash_flow = ZeroInflationCashFlow(
        10000.0, index, CPI.Flat, today, today + _years(1), _months(3), today + _years(1)
    )
    cash_flow.amount()

    flag = Flag()
    cash_flow.register_with(flag)
    flag.lower()
    index.set_zero_inflation_term_structure(curve())
    assert flag.is_up(), "the cash flow did not notify its observer of the new curve"


def test_extrapolation_regression() -> None:
    evaluation_date = _set_date_2007()
    rpi = UKRPI()
    _add_fixings(rpi, _monthly_schedule(date(1, _JUL, 2007)), _RPI)
    base_date = rpi.last_fixing_date()

    zero_curve = PiecewiseZeroInflationCurve(
        evaluation_date, base_date, Frequency.Monthly, _BOND_BASIS, _zero_helpers(rpi)
    )
    zero_curve.enable_extrapolation()
    zero_curve.zero_rate_at_time(10.0)

    yoy = YoYInflationIndex.from_underlying(rpi)
    yoy_curve = PiecewiseYoYInflationCurve(
        evaluation_date,
        base_date,
        _YY_DATA[0][1] / 100.0,
        yoy.frequency(),
        _BOND_BASIS,
        _yoy_helpers(yoy, _nominal_curve()),
    )
    yoy_curve.enable_extrapolation()
    yoy_curve.yoy_rate_at_time(10.0)


# Bootstraps on each day of a month. US swaps interpolate between monthly fixings. With helpers below one year the choice
# of the pillar has to take the weight of the interpolation into account, or the bootstrap fails at the start of a month:
# https://github.com/lballabio/QuantLib/issues/2454. European and British swaps observe the index of a month and do not
# have the problem.

# fmt: off
_US_SWAPS = [
    (_months(3), 0.0285), (_months(4), 0.0268), (_months(5), 0.0252), (_months(6), 0.0241), (_months(7), 0.0237),
    (_months(8), 0.0232), (_months(9), 0.0229), (_months(10), 0.0225), (_months(11), 0.0223), (_years(1), 0.0221),
    (_months(18), 0.0230), (_years(2), 0.0238), (_years(5), 0.0245), (_years(10), 0.0252), (_years(30), 0.0260),
]
_US_FIXINGS = [
    309.685, 310.326, 311.054, 311.538, 311.862, 312.104, 312.332, 312.558, 312.816, 313.025, 313.314, 313.580,
]
# fmt: on


def _bootstrap_failures(
    *,
    make_index: Callable[[], ZeroInflationIndex],
    fixings: Sequence[float],
    swaps: Sequence[tuple[Period, float]],
    calendar: Calendar,
    observation_lag: Period,
    settlement_days: int,
    convention: BusinessDayConvention,
    interpolation: CPI.InterpolationType,
    base_date: Date,
    last_date: Date,
    global_bootstraps: Sequence[bool],
) -> list[str]:
    """The evaluation dates from 1 February 2026 on for which the curve cannot be made."""
    failures: list[str] = []
    day_counter: DayCounter = _BOND_BASIS
    evaluation_date = date(1, _FEB, 2026)
    while evaluation_date <= last_date:
        set_evaluation_date(evaluation_date)
        index = make_index()
        for i, fixing in enumerate(fixings):
            index.add_fixing(date(1, _JAN, 2025) + _months(i), fixing)
        start = calendar.advance(evaluation_date, settlement_days, TimeUnit.Days) if settlement_days else evaluation_date
        helpers = [
            ZeroCouponInflationSwapHelper(
                SimpleQuote(rate),
                observation_lag,
                start + tenor,
                calendar,
                convention,
                day_counter,
                index,
                interpolation,
                start_date=start,
            )
            for tenor, rate in swaps
        ]
        for global_bootstrap in global_bootstraps:
            bootstrap = GlobalBootstrap(ZeroInflationTraits()) if global_bootstrap else None
            curve = PiecewiseZeroInflationCurve(
                evaluation_date, base_date, Frequency.Monthly, day_counter, helpers, bootstrap=bootstrap
            )
            try:
                curve.zero_rate(evaluation_date + _years(1))
            except LibraryException as error:
                failures.append(f"{evaluation_date}, {global_bootstrap=}: {error}")
        index.clear_fixings()
        evaluation_date += 1
    return failures


def _us_failures(global_bootstrap: bool) -> list[str]:
    return _bootstrap_failures(
        make_index=USCPI,
        fixings=_US_FIXINGS,
        swaps=_US_SWAPS,
        calendar=UnitedStates(UnitedStates.Market.GovernmentBond),
        observation_lag=_months(3),
        settlement_days=2,
        convention=_MODIFIED,
        interpolation=CPI.Linear,
        base_date=date(1, _NOV, 2025),
        last_date=date(28, _FEB, 2026),
        global_bootstraps=[global_bootstrap],
    )


def test_us_cpi_linear_bootstrap_at_month_start() -> None:
    assert _us_failures(global_bootstrap=False) == []


def test_eu_hicp_flat_bootstrap_at_month_start() -> None:
    # fmt: off
    fixings = [126.42, 126.81, 127.19, 127.51, 127.62, 127.85, 127.23, 127.58, 128.07, 128.41, 128.62, 128.89]
    swaps = [
        (1, 0.0182), (2, 0.0178), (3, 0.0185), (4, 0.0188), (5, 0.0190),
        (7, 0.0195), (10, 0.0201), (15, 0.0210), (20, 0.0218), (30, 0.0229),
    ]
    # fmt: on
    failures = _bootstrap_failures(
        make_index=EUHICPXT,
        fixings=fixings,
        swaps=[(_years(n), rate) for n, rate in swaps],
        calendar=TARGET(),
        observation_lag=_months(3),
        settlement_days=2,
        convention=_MODIFIED,
        interpolation=CPI.Flat,
        base_date=date(1, _DEC, 2025),
        last_date=date(28, _FEB, 2026),
        global_bootstraps=[False, True],
    )
    assert failures == []


def test_uk_rpi_flat_bootstrap_at_month_start() -> None:
    # fmt: off
    fixings = [378.2, 379.1, 380.3, 381.5, 382.0, 382.4, 381.8, 382.1, 383.0, 383.5, 383.9, 384.2]
    swaps = [
        (1, 0.0335), (2, 0.0328), (3, 0.0322), (5, 0.0318), (7, 0.0316),
        (10, 0.0315), (15, 0.0320), (20, 0.0325), (30, 0.0330), (50, 0.0332),
    ]
    # fmt: on
    failures = _bootstrap_failures(
        make_index=UKRPI,
        fixings=fixings,
        swaps=[(_years(n), rate) for n, rate in swaps],
        calendar=UnitedKingdom(),
        observation_lag=_months(2),
        settlement_days=0,
        convention=_MODIFIED,
        interpolation=CPI.Flat,
        base_date=date(1, _DEC, 2025),
        last_date=date(28, _FEB, 2026),
        global_bootstraps=[False, True],
    )
    assert failures == []


def test_us_cpi_linear_global_bootstrap_at_month_start() -> None:
    assert _us_failures(global_bootstrap=True) == []


def test_pillar_collision_with_different_month_lengths() -> None:
    """Two swaps do not get the same pillar when they mature in months of different length.

    The weight of the interpolation of day 16 is above one half in February and below it in March. So the pillars are
    chosen by the start date, which all helpers share, and not by the maturity.
    """
    swaps = [*_US_SWAPS[:10], (_months(13), 0.0220), *_US_SWAPS[10:]]
    failures = _bootstrap_failures(
        make_index=USCPI,
        fixings=[*_US_FIXINGS, 314.012, 314.382, 314.715],
        swaps=swaps,
        calendar=NullCalendar(),
        observation_lag=_months(3),
        settlement_days=0,
        convention=BusinessDayConvention.Unadjusted,
        interpolation=CPI.Linear,
        base_date=date(1, _NOV, 2025),
        last_date=date(31, _MAR, 2026),
        global_bootstraps=[False],
    )
    assert failures == []
