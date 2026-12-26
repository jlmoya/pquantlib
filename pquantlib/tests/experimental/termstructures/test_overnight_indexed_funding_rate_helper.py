"""OvernightIndexedFundingRateHelper against C++ v1.44.1.

C++ probe: migration-harness/cpp/probes/java/experimental/termstructures/overnight_indexed_funding_rate_helper_probe.cpp.
The last three tests are those of test-suite/overnightindexedfundingratehelper.cpp, with its inputs and tolerances.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.overnight_indexed_funding_rate_helper import (
    OvernightIndexedFundingRateHelper,
)
from pquantlib.indexes.ibor.aonia import Aonia
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.australia import Australia
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/experimental/termstructures/overnight/indexed/funding/rate/helper")["cases"]
_TODAY = Date.from_ymd(30, Month.September, 2025)
_US = UnitedStates(UnitedStates.Market.Settlement)
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_THREE_MONTHS = Period(3, TimeUnit.Months)


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _cases(kind: str) -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if c["name"].startswith(kind + "/")]


def _curve(r1: float, r2: float, r3: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(1, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, [r1, r2, r3], Actual365Fixed())


def _projection() -> InterpolatedZeroCurve:
    return _curve(0.040, 0.036, 0.042)


def _date(serial: int | None) -> Date | None:
    return None if serial is None else Date(serial)


def _period(value: list[int]) -> Period:
    return Period(value[0], TimeUnit(value[1]))


def _day_counter(name: str) -> DayCounter | None:
    day_counters: dict[str, DayCounter | None] = {
        "Actual/360": Actual360(),
        "Actual/365 (Fixed)": Actual365Fixed(),
        "": None,
    }
    return day_counters[name]


def _build(
    inputs: dict[str, Any], projection: YieldTermStructureProtocol, margin: float = 0.003
) -> OvernightIndexedFundingRateHelper:
    """Pass the arguments in the order of the C++ constructors."""
    curve = None if inputs["index"] == "no_curve" else projection
    calendar: Calendar = Australia() if inputs["aonia"] else _US
    index: OvernightIndex | None = Aonia(curve) if inputs["aonia"] else Sofr(curve)
    if inputs["index"] == "null":
        index = None
    last = (
        calendar,
        BusinessDayConvention(inputs["convention"]),
        inputs["end_of_month"],
        index,
        _period(inputs["payment_tenor"]),
        _day_counter(inputs["day_counter"]),
        inputs["payment_lag"],
        inputs["telescopic"],
        DateGeneration(inputs["rule"]),
        PillarChoice(inputs["pillar"]),
        _date(inputs["custom_pillar"]),
    )
    if inputs["start"] is not None:
        return OvernightIndexedFundingRateHelper.from_dates(
            margin, Date(inputs["start"]), Date(inputs["end"]), *last
        )
    return OvernightIndexedFundingRateHelper(margin, _period(inputs["tenor"]), inputs["settlement_days"], *last)


def _dates(h: OvernightIndexedFundingRateHelper) -> str:
    dates = [h.earliest_date(), h.maturity_date(), h.latest_relevant_date(), h.pillar_date(), h.latest_date()]
    return " ".join(str(d.serial_number()) for d in dates)


@pytest.mark.parametrize("case", _cases("options"))
def test_options(case: dict[str, Any]) -> None:
    expected = case["expected"]
    sofr = Sofr()
    for serial, fixing in next(c for c in _CASES if c["name"] == "fixings")["expected"]["fixings"]:
        sofr.add_fixing(Date(serial), fixing)
    helper = _build(case["inputs"], _projection())
    assert _dates(helper) == expected["dates"]
    swap = helper.swap()
    helper.set_term_structure(_curve(0.045, 0.043, 0.051))
    assert helper.swap() is swap

    coupons: list[str] = []
    for cf in swap.leg(0):
        assert isinstance(cf, Coupon)
        dates = [cf.accrual_start_date(), cf.accrual_end_date(), cf.date()]
        coupons.append(" ".join(str(d.serial_number()) for d in dates))
    assert coupons == expected["coupons"]
    assert [[cf.date().serial_number(), cf.amount()] for cf in swap.leg(1)] == expected["exchanges"]
    tolerance.tight(swap.npv(), expected["npv"])
    tolerance.tight(helper.implied_quote(), expected["implied_quote"])
    tolerance.tight(helper.quote_error(), expected["quote_error"])


@pytest.mark.parametrize("case", _cases("error"))
def test_messages(case: dict[str, Any]) -> None:
    with pytest.raises(LibraryException) as error:
        _build(case["inputs"], _projection()).implied_quote()
    assert str(error.value) == case["expected"]["message"]


@pytest.mark.parametrize("case", _cases("bootstrap"))
def test_bootstrap(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    helpers = [_build({**inputs, "tenor": q["tenor"]}, _projection(), q["margin"]) for q in inputs["quotes"]]
    curve = PiecewiseYieldCurve(Discount, _TODAY, helpers, Actual365Fixed())
    nodes = curve.nodes()
    assert [d.serial_number() for d, _ in nodes] == [d for d, _ in case["expected"]["nodes"]]
    for (_, actual), (_, expected) in zip(nodes, case["expected"]["nodes"], strict=True):
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("case", _cases("moving"))
def test_dates_follow_the_evaluation_date(case: dict[str, Any]) -> None:
    rows = case["expected"]["rows"]
    helper = _build(case["inputs"], FlatForward.from_rate(_TODAY, 0.04, Actual365Fixed()))
    differences: list[str] = []
    for row in rows:
        today, expected = row.split(" ", 1)
        ObservableSettings().evaluation_date = Date(int(today))
        if _dates(helper) != expected:
            differences.append(f"{today}: {_dates(helper)}, C++ {expected}")
    assert len(rows) == 365
    assert not differences, f"{len(differences)} differences, first {differences[0]}"


def test_given_dates_do_not_move() -> None:
    case = next(c for c in _CASES if c["name"] == "options/dated/default")
    helper = _build(case["inputs"], _projection())
    swap = helper.swap()
    ObservableSettings().evaluation_date = _TODAY + 1
    assert _dates(helper) == case["expected"]["dates"]
    assert helper.swap() is swap


def test_the_reference_is_complete() -> None:
    kinds = ("options", "error", "bootstrap", "moving")
    assert sum(len(_cases(kind)) for kind in kinds) + 1 == len(_CASES) == 70


def test_usd_cof_style_bootstrap() -> None:
    """C++ parity: ``testUsdCofStyleBootstrap``."""
    sofr = Sofr(FlatForward.from_rate(_TODAY, 0.04, Actual365Fixed()))
    long_margin = 0.0083935157
    quotes = [
        (Period(3, TimeUnit.Months), 0.0008750000),
        (Period(6, TimeUnit.Months), 0.0020333333),
        (Period(9, TimeUnit.Months), 0.0026166667),
        (Period(1, TimeUnit.Years), 0.0032250000),
        (Period(2, TimeUnit.Years), 0.0053769087),
        (Period(3, TimeUnit.Years), 0.0068085774),
        (Period(4, TimeUnit.Years), 0.0076010466),
        *((Period(n, TimeUnit.Years), long_margin) for n in (5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40)),
    ]
    helpers = [
        OvernightIndexedFundingRateHelper(
            margin, tenor, 2, _US, _MODIFIED_FOLLOWING, False, sofr, _THREE_MONTHS, Actual360(), 2, True
        )
        for tenor, margin in quotes
    ]
    curve = PiecewiseYieldCurve(Discount, _TODAY, helpers, Actual365Fixed())
    curve.discount(helpers[-1].pillar_date())

    start = _US.advance(_TODAY, 2, TimeUnit.Days, _FOLLOWING)
    for helper, (tenor, margin) in zip(helpers, quotes, strict=True):
        maturity = _US.advance(start, tenor.length, tenor.units, _MODIFIED_FOLLOWING, False)
        assert helper.pillar_date() == _US.advance(maturity, 2, TimeUnit.Days, _FOLLOWING)
        assert __import__('tolspy3').under((helper.implied_quote()), (margin), (1.0e-11), False, 'pquantlib/tests/experimental/termstructures/test_overnight_indexed_funding_rate_helper.py:218'), str(tenor)


def test_lagged_cash_flows_and_dated_constructor() -> None:
    """C++ parity: ``testLaggedCashFlowsAndDatedConstructor``."""
    sofr = Sofr(FlatForward.from_rate(_TODAY, 0.041, Actual365Fixed()))
    start = Date.from_ymd(2, Month.October, 2025)
    end = start + Period(2, TimeUnit.Years)
    helper = OvernightIndexedFundingRateHelper.from_dates(
        0.003, start, end, _US, _MODIFIED_FOLLOWING, False, sofr, _THREE_MONTHS, Actual360(), 2, True
    )
    discount_curve = FlatForward.from_rate(_TODAY, 0.047, Actual365Fixed())
    helper.set_term_structure(discount_curve)

    overnight_leg, exchanges = helper.swap().legs()
    maturity = _US.adjust(end, _MODIFIED_FOLLOWING)
    expected_initial = _US.advance(start, 2, TimeUnit.Days, _FOLLOWING)
    expected_final = _US.advance(maturity, 2, TimeUnit.Days, _FOLLOWING)
    assert [cf.date() for cf in exchanges] == [expected_initial, expected_final]
    assert overnight_leg[-1].date() == expected_final
    assert helper.maturity_date() == maturity
    assert helper.pillar_date() == expected_final

    overnight_npv = annuity = 0.0
    for cf in overnight_leg:
        assert isinstance(cf, Coupon)
        discount = discount_curve.discount(cf.date())
        overnight_npv += cf.amount() * discount
        annuity += cf.nominal() * cf.accrual_period() * discount
    exchanged = 100.0 * discount_curve.discount(expected_initial) - 100.0 * discount_curve.discount(expected_final)
    assert __import__('tolspy3').under((helper.implied_quote()), ((exchanged - overnight_npv) / annuity), (1.0e-13), True, 'pquantlib/tests/experimental/termstructures/test_overnight_indexed_funding_rate_helper.py:248')


def test_same_day_overnight_pillar() -> None:
    """C++ parity: ``testSameDayOvernightPillar``."""
    today = Date.from_ymd(15, Month.July, 2026)
    ObservableSettings().evaluation_date = today
    ObservableSettings().include_reference_date_events = False
    aonia = Aonia(FlatForward.from_rate(today, 0.04, Actual365Fixed()))
    margin = SimpleQuote(0.0004)
    helper = OvernightIndexedFundingRateHelper(
        margin, Period(1, TimeUnit.Days), 0, Australia(), _FOLLOWING, False, aonia, Period(12, TimeUnit.Months),
        Actual365Fixed(), 0, True,
    )  # fmt: skip
    curve = PiecewiseYieldCurve(Discount, today, [helper], Actual365Fixed())
    assert helper.pillar_date() == Date.from_ymd(16, Month.July, 2026)
    curve.discount(helper.pillar_date())
    assert __import__('tolspy3').under((helper.implied_quote()), (margin.value()), (1.0e-11), True, 'pquantlib/tests/experimental/termstructures/test_overnight_indexed_funding_rate_helper.py:265')
