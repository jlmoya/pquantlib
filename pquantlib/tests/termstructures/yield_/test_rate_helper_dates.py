"""Dates of rate helpers for every evaluation date in 2026, and what the helpers refuse, against C++.

C++ probe: migration-harness/cpp/probes/java/termstructures/yield/rate_helper_dates_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.overnight_indexed_funding_rate_helper import (
    OvernightIndexedFundingRateHelper,
)
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.corra import Corra
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.yield_.bma_swap_rate_helper import BMASwapRateHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.multiple_resets_swap_rate_helper import MultipleResetsSwapRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.overnight_index_future_rate_helper import OvernightIndexFutureRateHelper
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/rate/helper/dates")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FOLLOWING = BusinessDayConvention.Following

type _Helper = BootstrapHelper[Any]


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _joint() -> Calendar:
    return JointCalendar([BMAIndex().fixing_calendar(), USDLibor(_months(3)).fixing_calendar()])


def _bma(calendar: Calendar, libor: IborIndex | None = None) -> BMASwapRateHelper:
    return BMASwapRateHelper(
        0.03,
        _years(5),
        3,
        calendar,
        _months(3),
        _FOLLOWING,
        Actual360(),
        BMAIndex(),
        libor if libor is not None else USDLibor(_months(3)),
    )


def _resets(index: IborIndex, tenor: Period, n: int) -> MultipleResetsSwapRateHelper:
    return MultipleResetsSwapRateHelper(2, tenor, 0.03, index, n)


def _swap(settlement_days: int | None) -> SwapRateHelper:
    index = Euribor3M()
    return SwapRateHelper(
        0.03, _years(2), index.fixing_calendar(), Frequency.Annual, _FOLLOWING, Actual360(), index,
        settlement_days=settlement_days,
    )


def _ois(settlement_days: int | None, tenor: Period, index: OvernightIndex, lag: int) -> OISRateHelper:
    return OISRateHelper(settlement_days, tenor, 0.03, index, None, True, lag)


_HELPERS: dict[str, Callable[[], _Helper]] = {
    "deposit/Euribor3M": lambda: DepositRateHelper(0.03, ibor_index=Euribor3M()),
    "deposit/USDLibor3M": lambda: DepositRateHelper(0.03, ibor_index=USDLibor(_months(3))),
    "deposit/Sofr": lambda: DepositRateHelper(0.03, ibor_index=Sofr()),
    "fra/USDLibor3M": lambda: FraRateHelper(0.03, 3, ibor_index=USDLibor(_months(3))),
    "fra/USDLibor3M/par": lambda: FraRateHelper(
        0.03, 3, ibor_index=USDLibor(_months(3)), use_indexed_coupon=False
    ),
    "fra/imm": lambda: FraRateHelper(0.03, imm_offset_start=1, imm_offset_end=2, ibor_index=Euribor3M()),
    "bma/joint": lambda: _bma(_joint()),
    "bma/US": lambda: _bma(UnitedStates(UnitedStates.Market.Settlement)),
    "swap/Euribor3M/index": lambda: _swap(None),
    "swap/Euribor3M/2days": lambda: _swap(2),
    "ois/Estr": lambda: _ois(2, _years(1), Estr(), 0),
    "ois/Sofr": lambda: _ois(2, _years(2), Sofr(), 2),
    "ois/Sonia": lambda: _ois(None, _months(6), Sonia(), 0),
    "ois/Corra": lambda: _ois(None, _months(3), Corra(), 1),
    "multiple_resets/Euribor3M/2Y": lambda: _resets(Euribor3M(), _years(2), 2),
    "multiple_resets/Euribor3M/5Y": lambda: _resets(Euribor3M(), _years(5), 4),
    "multiple_resets/USDLibor1M/1Y": lambda: _resets(USDLibor(_months(1)), _years(1), 3),
}


@pytest.mark.parametrize("name", _HELPERS)
def test_dates(name: str) -> None:
    rows = _REFERENCE["dates/" + name]["rows"]
    assert len(rows) == 365
    differences: list[str] = []
    for row in rows:
        today, *expected = (int(x) for x in row.split())
        ObservableSettings().evaluation_date = Date(today)
        h = _HELPERS[name]()
        dates = (h.earliest_date(), h.maturity_date(), h.latest_relevant_date(), h.pillar_date(), h.latest_date())
        actual = [d.serial_number() for d in dates]
        if actual != expected:
            differences.append(f"{today}: {actual}, C++ {expected}")
    assert not differences, f"{len(differences)} differences, first {differences[0]}"


def _future(date: Date | None) -> OvernightIndexFutureRateHelper:
    start, end = Date.from_ymd(16, Month.December, 2015), Date.from_ymd(16, Month.March, 2016)
    return OvernightIndexFutureRateHelper(
        SimpleQuote(97.0), start, end, Estr(), pillar=PillarChoice.CustomDate, custom_pillar_date=date
    )


def _ois_pillar(date: Date | None) -> OISRateHelper:
    return OISRateHelper(2, _years(1), 0.03, Estr(), pillar=PillarChoice.CustomDate, custom_pillar_date=date)


def _swap_without_pillar_date(date: Date | None) -> SwapRateHelper:
    index = Euribor3M()
    return SwapRateHelper(
        0.03, _years(2), index.fixing_calendar(), Frequency.Annual, _FOLLOWING, Actual360(), index,
        pillar=PillarChoice.CustomDate, custom_pillar_date=date,
    )


def _funding(date: Date | None) -> OvernightIndexedFundingRateHelper:
    return OvernightIndexedFundingRateHelper(
        0.003, _years(1), 2, Euribor3M().fixing_calendar(), _FOLLOWING, False, Estr(_curve()), _months(3), Actual360(),
        pillar=PillarChoice.CustomDate, custom_pillar_date=date,
    )


def _zero_inflation(interpolation: InterpolationType, date: Date | None) -> ZeroCouponInflationSwapHelper:
    return ZeroCouponInflationSwapHelper(
        0.03, _months(3), _TODAY + _years(2), Euribor3M().fixing_calendar(), _FOLLOWING, Actual360(), EUHICP(),
        interpolation, PillarChoice.CustomDate, date,
    )


def _yoy_inflation(interpolation: InterpolationType, date: Date | None) -> YearOnYearInflationSwapHelper:
    return YearOnYearInflationSwapHelper(
        0.03, _months(3), _TODAY + _years(2), Euribor3M().fixing_calendar(), _FOLLOWING, Actual360(),
        YoYInflationIndex.from_underlying(EUHICP()), interpolation, _curve(), PillarChoice.CustomDate, date,
    )


_ON_A_CURVE_OR_NOT: dict[str, Callable[[], _Helper]] = {
    "deposit": _HELPERS["deposit/Euribor3M"],
    "fra": lambda: FraRateHelper(0.03, 3, ibor_index=Euribor3M()),
    "bma": _HELPERS["bma/joint"],
    "bma with a Libor curve": lambda: _bma(_joint(), USDLibor(_months(3), _curve())),
    "ois": _HELPERS["ois/Estr"],
    "multiple resets": _HELPERS["multiple_resets/Euribor3M/2Y"],
}
_REFUSED: dict[str, Callable[[], _Helper]] = {
    "overnight future: pillar too early": lambda: _future(Date.from_ymd(15, Month.December, 2015)),
    "overnight future: pillar too late": lambda: _future(Date.from_ymd(17, Month.March, 2016)),
    "ois: pillar too early": lambda: _ois_pillar(_TODAY),
    "ois: pillar too late": lambda: _ois_pillar(_TODAY + _years(2)),
    "multiple resets: odd number": lambda: _resets(Euribor3M(), _months(9), 2),
}


_WITHOUT_PILLAR_DATE: dict[str, Callable[[Date | None], object]] = {
    "fra": lambda date: FraRateHelper(
        0.03, 3, ibor_index=Euribor3M(), pillar=PillarChoice.CustomDate, custom_pillar_date=date
    ),
    "swap": _swap_without_pillar_date,
    "ois": _ois_pillar,
    "overnight future": _future,
    "funding": _funding,
    "zero inflation, flat": lambda date: _zero_inflation(InterpolationType.Flat, date),
    "yoy inflation, flat": lambda date: _yoy_inflation(InterpolationType.Flat, date),
    "zero inflation, linear": lambda date: _zero_inflation(InterpolationType.Linear, date),
    "yoy inflation, linear": lambda date: _yoy_inflation(InterpolationType.Linear, date),
}


def _error(f: Callable[[], object]) -> str:
    try:
        f()
    except LibraryException as e:
        return str(e)
    return "no error"


@pytest.mark.parametrize("name", _ON_A_CURVE_OR_NOT)
def test_implied_quote_with_and_without_a_curve(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    helper = _ON_A_CURVE_OR_NOT[name]()
    assert _error(helper.implied_quote) == _REFERENCE[f"error/{name} without a curve"]
    helper.set_term_structure(_curve())
    assert _error(helper.implied_quote) == _REFERENCE[f"error/{name} on a curve"]


@pytest.mark.parametrize("name", _REFUSED)
def test_what_is_refused(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    assert _error(_REFUSED[name]) == _REFERENCE["error/" + name]


@pytest.mark.parametrize("no_date", [None, Date()], ids=["none", "null date"])
@pytest.mark.parametrize("name", _WITHOUT_PILLAR_DATE)
def test_a_custom_pillar_without_a_date(name: str, no_date: Date | None) -> None:
    ObservableSettings().evaluation_date = _TODAY
    assert _error(lambda: _WITHOUT_PILLAR_DATE[name](no_date)) == _REFERENCE[f"error/{name}: no pillar date"]


def test_the_reference_is_complete() -> None:
    assert len(_REFERENCE) == (
        len(_HELPERS) + 2 * len(_ON_A_CURVE_OR_NOT) + len(_REFUSED) + len(_WITHOUT_PILLAR_DATE)
    )


def test_helper_dates_from_non_business_evaluation_date() -> None:
    """C++ parity: ``testHelperDatesFromNonBusinessEvaluationDate`` (test-suite/piecewiseyieldcurve.cpp:2422)."""
    today = Date.from_ymd(20, Month.June, 2026)  # Saturday
    ObservableSettings().evaluation_date = today

    euribor6m = Euribor6M()
    calendar = euribor6m.fixing_calendar()
    convention, end_of_month = euribor6m.business_day_convention(), euribor6m.end_of_month()
    expected_spot = calendar.advance(today, euribor6m.fixing_days(), TimeUnit.Days)

    deposit = DepositRateHelper(
        0.03, _months(6), euribor6m.fixing_days(), calendar, convention, end_of_month, euribor6m.day_counter()
    )
    assert deposit.earliest_date() == expected_spot

    fra = FraRateHelper(0.03, 3, ibor_index=euribor6m)
    assert fra.earliest_date() == calendar.advance(expected_spot, 3, TimeUnit.Months, convention, end_of_month)

    bma_calendar = _joint()
    bma = BMASwapRateHelper(
        SimpleQuote(0.75),
        _years(5),
        3,
        bma_calendar,
        _months(3),
        _FOLLOWING,
        Actual360(),
        BMAIndex(),
        USDLibor(_months(3)),
    )
    assert bma.earliest_date() == bma_calendar.advance(today, 3, TimeUnit.Days, _FOLLOWING)
