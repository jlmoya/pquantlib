"""The curve that ends in an ultimate forward rate.

# C++ parity: test-suite/ultimateforwardtermstructure.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.interest_rate import InterestRate
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.ultimate_forward_term_structure import UltimateForwardTermStructure
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag

_CONTINUOUS = Compounding.Continuous
_NO_FREQUENCY = Frequency.NoFrequency


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


class CommonVars:
    def __init__(self) -> None:
        self.settlement_days = 2
        convention = BusinessDayConvention.Unadjusted
        self.day_count = SimpleDayCounter()
        self.calendar = NullCalendar()
        self.ftk_curve = RelinkableYieldTermStructure()
        index = IborIndex(
            "FTK_IDX", Period(6, TimeUnit.Months), self.settlement_days, EURCurrency(), self.calendar, convention,
            False, self.day_count, self.ftk_curve,
        )  # fmt: skip
        swap_data = [
            (1, -0.00315), (2, -0.00205), (3, -0.00144), (4, -0.00068), (5, 0.00014), (6, 0.00103), (7, 0.00194),
            (8, 0.00288), (9, 0.00381), (10, 0.00471), (12, 0.0063), (15, 0.00808), (20, 0.00973), (25, 0.01035),
            (30, 0.01055), (40, 0.0103), (50, 0.0103),
        ]  # fmt: skip
        ufr = InterestRate(0.023, self.day_count, Compounding.Compounded, Frequency.Annual)
        self.ufr_rate = SimpleQuote(ufr.equivalent_rate(_CONTINUOUS, Frequency.Annual, 1.0).rate())
        self.fsp = _years(20)
        self.alpha = 0.1

        today = self.calendar.adjust(Date.from_ymd(29, Month.March, 2019))
        ObservableSettings().evaluation_date = today
        self.settlement = self.calendar.advance(today, self.settlement_days, TimeUnit.Days)
        instruments = [
            SwapRateHelper(rate, _years(n), self.calendar, Frequency.Annual, convention, self.day_count, index)
            for n, rate in swap_data
        ]
        ftk_curve = PiecewiseYieldCurve(
            Discount, self.settlement, instruments, self.day_count, interpolator=LogLinear()
        )
        ftk_curve.enable_extrapolation()
        self.ftk_curve.link_to(ftk_curve)

    def ufr_curve(self, llfr: Quote, fsp: Period | None = None) -> UltimateForwardTermStructure:
        return UltimateForwardTermStructure(
            self.ftk_curve, llfr, self.ufr_rate, self.fsp if fsp is None else fsp, self.alpha
        )


def _calculate_llfr(ts: YieldTermStructure, fsp: Period) -> Quote:
    cut_off = ts.time_from_reference(ts.reference_date() + fsp)
    llfr = 0.0
    for ttm, weight in [(25.0, 1.0), (30.0, 0.5), (40.0, 0.25), (50.0, 0.125)]:
        llfr += weight * ts.forward_rate(cut_off, ttm, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
    return SimpleQuote(8.0 / 15.0 * llfr)


def _calculate_extrapolated_forward(t: float, fsp: float, llfr: float, ufr: float, alpha: float) -> float:
    delta_t = t - fsp
    beta = (1.0 - math.exp(-alpha * delta_t)) / (alpha * delta_t)
    return ufr + (llfr - ufr) * beta


def _check_dutch_bank_rates(
    expected_rates: Sequence[tuple[int, float]],
    rounding: int | None = None,
    compounding: Compounding = Compounding.Compounded,
    frequency: Frequency = Frequency.Annual,
    tolerance: float = 1.0e-4,
) -> None:
    common = CommonVars()
    llfr = _calculate_llfr(common.ftk_curve, common.fsp)
    curve = UltimateForwardTermStructure(
        common.ftk_curve, llfr, common.ufr_rate, common.fsp, common.alpha, rounding, compounding, frequency
    )
    errors: list[str] = []
    for n, expected in expected_rates:
        maturity = common.settlement + _years(n)
        actual = curve.zero_rate(maturity, compounding, frequency, result_day_counter=common.day_count).rate()
        if not abs(actual - expected) <= tolerance:
            errors.append(f"{n} years: calculated {actual}, expected {expected}")
    assert not errors, "\n".join(errors)


def test_dutch_central_bank_rates() -> None:
    _check_dutch_bank_rates(
        [
            (10, 0.00477), (20, 0.01004), (30, 0.01223), (40, 0.01433), (50, 0.01589), (60, 0.01702), (70, 0.01785),
            (80, 0.01849), (90, 0.01899), (100, 0.01939),
        ]
    )  # fmt: skip


def test_dutch_central_bank_rates_with_rounding() -> None:
    _check_dutch_bank_rates(
        [
            (10, 0.005), (20, 0.01), (30, 0.012), (40, 0.014), (50, 0.016), (60, 0.017), (70, 0.018), (80, 0.018),
            (90, 0.019), (100, 0.019),
        ],
        3, Compounding.Compounded, Frequency.Annual, 1.0e-12,
    )  # fmt: skip


def test_dutch_central_bank_rates_with_rounding_and_continuous_compounding() -> None:
    _check_dutch_bank_rates(
        [
            (10, 0.00477), (20, 0.01002), (30, 0.01211), (40, 0.01417), (50, 0.01571), (60, 0.01683), (70, 0.01766),
            (80, 0.01829), (90, 0.01878), (100, 0.01917),
        ],
        5, _CONTINUOUS, _NO_FREQUENCY, 1.0e-12,
    )  # fmt: skip


def test_extrapolated_forward() -> None:
    common = CommonVars()
    llfr = SimpleQuote(0.0125)
    curve = common.ufr_curve(llfr)
    cut_off = curve.time_from_reference(curve.reference_date() + common.fsp)
    errors: list[str] = []
    for n in range(20, 101, 10):
        t = curve.time_from_reference(common.settlement + _years(n))
        actual = curve.forward_rate(cut_off, t, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
        if n == 20:
            # The formula is 0/0 at the smoothing point, and what C++ checks against NaN always holds.
            assert t == cut_off
            assert math.isfinite(actual)
            continue
        expected = _calculate_extrapolated_forward(t, cut_off, llfr.value(), common.ufr_rate.value(), common.alpha)
        if not abs(actual - expected) <= 1.0e-10:
            errors.append(f"{n} years: calculated {actual}, expected {expected}")
    assert not errors, "\n".join(errors)


def test_zero_rate_at_first_smoothing_point() -> None:
    common = CommonVars()
    curve = common.ufr_curve(SimpleQuote(0.0125))
    cut_off = curve.time_from_reference(curve.reference_date() + common.fsp)
    actual = curve.zero_rate(cut_off, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
    expected = common.ftk_curve.zero_rate(cut_off, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
    assert abs(actual - expected) <= 1.0e-10


def test_that_inspectors_equal_to_base_curve() -> None:
    common = CommonVars()
    curve = common.ufr_curve(SimpleQuote(0.0125))
    assert curve.day_counter() == common.ftk_curve.day_counter()
    assert curve.reference_date() == common.ftk_curve.reference_date()
    assert curve.max_date() != common.ftk_curve.max_date()
    assert curve.max_time() != common.ftk_curve.max_time()


@pytest.mark.parametrize("years", [0, -1])
def test_exception_when_fsp_less_or_equal_zero(years: int) -> None:
    common = CommonVars()
    with pytest.raises(LibraryException, match="first smoothing point must be a period with positive length"):
        common.ufr_curve(SimpleQuote(0.0125), _years(years))


def test_observability() -> None:
    common = CommonVars()
    llfr, ufr = SimpleQuote(0.0125), SimpleQuote(0.02)
    curve = UltimateForwardTermStructure(common.ftk_curve, llfr, ufr, common.fsp, common.alpha)
    flag = Flag()
    curve.register_with(flag)
    llfr.set_value(0.012)
    assert flag.is_up(), "observer was not notified of LLFR change"
    flag.lower()
    ufr.set_value(0.019)
    assert flag.is_up(), "observer was not notified of UFR change"
