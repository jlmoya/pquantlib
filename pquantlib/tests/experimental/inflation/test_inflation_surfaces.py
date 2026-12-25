"""Price surfaces of inflation caps and floors against C++: short maturities, halves of years, refusals."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.experimental.inflation.interpolated_cpi_cap_floor_term_price_surface import (
    InterpolatedCPICapFloorTermPriceSurface,
)
from pquantlib.experimental.inflation.interpolated_yoy_cap_floor_term_price_surface import (
    InterpolatedYoYCapFloorTermPriceSurface,
)
from pquantlib.experimental.inflation.interpolated_yoy_optionlet_stripper import (
    InterpolatedYoYOptionletStripper,
)
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationUnitDisplacedBlackCapFloorEngine,
)
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.yoy_inflation_term_structure import YoYInflationTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/inflation/inflation/surfaces")["cases"]
}
_TODAY: Final = Date.from_ymd(23, Month.November, 2007)
_NODES: Final = [Date.from_ymd(1, Month.October, 2007), Date.from_ymd(23, Month.November, 2047)]
_RATES: Final = [0.0238, 0.0277]
_DAY_COUNTER: Final = Thirty360(Convention.BondBasis)
_FLOORS: Final = [[0.5, 2.0, 7.0, 31.6], [1.0, 6.0, 16.0, 56.08], [3.0, 21.0, 43.0, 114.355]]
_CAPS: Final = [[6.0, 100.0, 185.0, 434.29], [1.5, 30.0, 64.0, 184.33], [0.6, 6.0, 17.0, 66.42]]
_CAP_STRIKES: Final = [0.02, 0.025, 0.03]
_FLOOR_STRIKES: Final = [0.01, 0.015, 0.02]


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


_COMMON: Final = [_years(1), _years(3), _years(5), _years(10)]
_HALVES: Final = [_months(6), _months(30), _months(54), _months(102)]
_BRIEF: Final = [_months(3), _months(30), _months(54), _years(10)]


@pytest.fixture(autouse=True)
def _market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    yield
    IndexManager().clear_histories()


def _index() -> YoYInflationIndex:
    index = YoYInflationIndex.from_underlying(EUHICP(), interpolated=False)
    index.set_yoy_inflation_term_structure(
        InterpolatedYoYInflationCurve(_TODAY, _NODES, _RATES, Frequency.Monthly, _DAY_COUNTER)
    )
    return index


def _surface(
    maturities: Sequence[Period],
    floors: list[list[float]] = _FLOORS,
    caps: list[list[float]] = _CAPS,
    reference: Date = _TODAY,
) -> InterpolatedYoYCapFloorTermPriceSurface:
    return InterpolatedYoYCapFloorTermPriceSurface(
        fixing_days=0,
        yy_lag=_months(3),
        yii=_index(),
        interpolation=InterpolationType.Flat,
        nominal=FlatForward.from_rate(reference, 0.045, _DAY_COUNTER),
        day_counter=_DAY_COUNTER,
        calendar=TARGET(),
        bdc=BusinessDayConvention.ModifiedFollowing,
        c_strikes=_CAP_STRIKES,
        f_strikes=_FLOOR_STRIKES,
        cf_maturities=maturities,
        c_price=np.array(caps),
        f_price=np.array(floors),
    )


def _described(s: InterpolatedYoYCapFloorTermPriceSurface) -> dict[str, object]:
    curve = s.yoy_ts()
    assert isinstance(curve, YoYInflationTermStructure)
    times, swap_rates = s.atm_yoy_swap_time_rates()
    d = _years(4)
    return {
        "times": times,
        "swap rates": swap_rates,
        "dates": [x.serial for x in s.atm_yoy_swap_date_rates()[0]],
        "rates": [curve.yoy_rate(_TODAY + _years(i) - _months(3)) for i in range(1, 10)],
        "prices": [
            [s.price(d, k), s.cap_price(d, k), s.floor_price(d, k)] for k in (0.005, 0.0175, 0.0225, 0.035)
        ],
        "base date": s.base_date().serial,
        "last date": s.max_date().serial,
    }


@pytest.mark.parametrize(
    ("name", "maturities"), [("years", _COMMON), ("halves of years", _HALVES), ("three months", _BRIEF)]
)
def test_year_on_year(name: str, maturities: Sequence[Period]) -> None:
    actual = _described(_surface(maturities))
    assert actual.keys() == _EXPECTED[name].keys()
    check(actual, _EXPECTED[name], name)


def test_refused() -> None:
    apart = [[*row[:3], row[3] + 2000.0] for row in _CAPS]
    low, high = copy.deepcopy(_FLOORS), copy.deepcopy(_CAPS)
    for i, (floor, cap) in enumerate([(0.3, 0.9), (0.5, 0.5), (1.0, 0.4)]):
        low[i][3], high[i][3] = floor, cap
    actual = {
        "no intersection": outcome(lambda: _described(_surface(_COMMON, caps=apart))),
        "below the bound": outcome(lambda: _described(_surface(_COMMON, low, high))),
        "another reference date": outcome(
            lambda: _described(_surface(_COMMON, reference=_TODAY + _months(9)))
        ),
    }
    assert actual == _EXPECTED["refused"]


def test_another_evaluation_date() -> None:
    surface = _surface(_COMMON)
    dates = [surface.reference_date().serial]
    ObservableSettings().evaluation_date = _TODAY + 30
    dates.append(surface.reference_date().serial)
    assert dates == _EXPECTED["another evaluation date"]["reference dates"]


def _stripped(maturities: Sequence[Period]) -> Callable[[], list[float]]:
    def volatilities() -> list[float]:
        nominal = FlatForward.from_rate(_TODAY, 0.045, _DAY_COUNTER)
        stripper = InterpolatedYoYOptionletStripper()
        engine = YoYInflationUnitDisplacedBlackCapFloorEngine(_index(), None, nominal)
        stripper.initialize(_surface(maturities), engine, -0.5)
        return stripper.slice(_TODAY + _years(2))[1]

    return volatilities


def test_stripped_volatilities() -> None:
    actual = {"years": outcome(_stripped(_COMMON)), "three months": outcome(_stripped(_BRIEF))}
    check(actual, _EXPECTED["stripped"])


def test_consumer_prices() -> None:
    curve = InterpolatedZeroInflationCurve(_TODAY, _NODES, _RATES, Frequency.Monthly, _DAY_COUNTER)
    index = EUHICP()
    index.set_zero_inflation_term_structure(curve)
    for i in range(12):
        index.add_fixing(_NODES[0] - _months(i), 104.0 - 0.2 * i, True)

    def surface(caps: list[list[float]] = _CAPS) -> InterpolatedCPICapFloorTermPriceSurface:
        return InterpolatedCPICapFloorTermPriceSurface(
            1.0,
            0.02,
            _months(3),
            TARGET(),
            BusinessDayConvention.ModifiedFollowing,
            _DAY_COUNTER,
            index,
            InterpolationType.Flat,
            FlatForward.from_rate(_TODAY, 0.045, _DAY_COUNTER),
            _CAP_STRIKES,
            _FLOOR_STRIKES,
            _COMMON,
            np.array(caps),
            np.array(_FLOORS),
        )

    rising = copy.deepcopy(_CAPS)
    rising[2][1] = 31.5
    actual = {
        "base date": surface().base_date().serial,
        "at the money": surface().atm_rate(_TODAY + _years(4)),
        "price": surface().price(_TODAY + _years(4), 0.0275),
        "rising cap prices": outcome(lambda: surface(rising)),
    }
    assert actual.keys() == _EXPECTED["consumer prices"].keys()
    check(actual, _EXPECTED["consumer prices"])
