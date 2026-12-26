"""The Gaussian engines for swaptions on float-float and on nonstandard swaps, with each of their options.

Reference: ``migration-harness/cpp/probes/java/pricingengines/swaption/exotic_gaussian1d_engines_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import BermudanExercise, EuropeanExercise, Exercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.float_float_swaption import FloatFloatSwaption
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.basket_generating_engine import CalibrationBasketType
from pquantlib.pricingengines.swaption.gaussian1d_floatfloat_swaption_engine import (
    Gaussian1dFloatFloatSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_nonstandard_swaption_engine import (
    Gaussian1dNonstandardSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_roll_back import Probabilities
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.rebated_exercise import RebatedExercise
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import (
    ConstantSwaptionVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in load("java/pricingengines/swaption/exotic/gaussian1d/engines")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FIXED = Actual365Fixed()
_CURVE = FlatForward.from_rate(_TODAY, 0.03, _FIXED)
_OTHER = FlatForward.from_rate(_TODAY, 0.025, _FIXED)
_EURIBOR = Euribor(Period(6, TimeUnit.Months), _CURVE)
_CMS10 = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), _CURVE)
_CMS2 = EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), _CURVE)
_CMS_SPREAD = SwapSpreadIndex("spread", _CMS10, _CMS2, 1.5, -1.25)
_DATES = [
    Date.from_ymd(15, Month.September, 2016),
    Date.from_ymd(15, Month.September, 2017),
    Date.from_ymd(13, Month.September, 2018),
]
_BERMUDAN = BermudanExercise(_DATES)
_REBATED = RebatedExercise(
    _BERMUDAN, [1.0, -0.5, 0.75], 5, TARGET(), BusinessDayConvention.Following
)
_FROM_TODAY = BermudanExercise([_TODAY, *_DATES])
_TYPES = {"payer": SwapType.Payer, "receiver": SwapType.Receiver}


@dataclass(frozen=True)
class _Setting:
    extrapolate: bool = True
    flat: bool = False
    spread: bool = False
    curve: bool = False
    today: bool = False
    probabilities: Probabilities = Probabilities.None_


_SETTINGS = {
    "plain": _Setting(),
    "flat": _Setting(flat=True),
    "cut": _Setting(extrapolate=False),
    "spread": _Setting(spread=True),
    "curve": _Setting(curve=True),
    "today": _Setting(today=True),
    "naive": _Setting(probabilities=Probabilities.Naive),
    "digital": _Setting(True, True, True, True, True, Probabilities.Digital),
}


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _model() -> Gsr:
    return Gsr(_CURVE, [Date.from_ymd(16, Month.September, 2017)], [0.012, 0.009], 0.02, 60.0)


def _float_engine(name: str) -> Gaussian1dFloatFloatSwaptionEngine:
    s = _SETTINGS[name]
    return Gaussian1dFloatFloatSwaptionEngine(
        _model(),
        8,
        5.0,
        s.extrapolate,
        s.flat,
        SimpleQuote(0.02) if s.spread else None,
        _OTHER if s.curve else None,
        s.today,
        s.probabilities,
    )


def _step_engine(name: str) -> Gaussian1dNonstandardSwaptionEngine:
    s = _SETTINGS[name]
    return Gaussian1dNonstandardSwaptionEngine(
        _model(),
        8,
        5.0,
        s.extrapolate,
        s.flat,
        SimpleQuote(0.02) if s.spread else None,
        _OTHER if s.curve else None,
        s.probabilities,
    )


def _schedule(months: int) -> Schedule:
    modified = BusinessDayConvention.ModifiedFollowing
    return Schedule.from_rule(
        Date.from_ymd(18, Month.September, 2016),
        Date.from_ymd(18, Month.September, 2019),
        Period(months, TimeUnit.Months),
        TARGET(),
        modified,
        modified,
        DateGeneration.Forward,
        False,
    )


_STEPS1 = [100.0, 100.0, 80.0, 80.0, 60.0, 60.0]


def _float_swap(swap_type: SwapType, kind: str) -> FloatFloatSwap:
    half, year, d360 = _schedule(6), _schedule(12), Actual360()
    if kind == "ibor":
        return FloatFloatSwap(
            swap_type,
            _STEPS1,
            [100.0, 80.0, 60.0],
            half,
            _EURIBOR,
            d360,
            year,
            _EURIBOR,
            _FIXED,
            True,
            True,
            spread1=[0.001] * 6,
            gearing2=[1.0, 0.9, 1.1],
        )
    if kind == "cms":
        return FloatFloatSwap(
            swap_type,
            100.0,
            100.0,
            half,
            _EURIBOR,
            d360,
            year,
            _CMS10,
            _FIXED,
            capped_rate1=0.035,
            floored_rate1=0.02,
            spread2=-0.001,
            capped_rate2=0.034,
            floored_rate2=0.025,
        )
    if kind == "fixed":
        return FloatFloatSwap(
            swap_type,
            100.0,
            90.0,
            year,
            _EURIBOR,
            d360,
            half,
            _EURIBOR,
            d360,
            gearing1=0.0,
            spread1=0.028,
        )
    return FloatFloatSwap(
        swap_type,
        100.0,
        100.0,
        half,
        _CMS_SPREAD,
        d360,
        year,
        _CMS2,
        _FIXED,
        gearing1=2.0,
        spread1=0.015,
        floored_rate1=0.02,
        capped_rate2=0.04,
    )


def _fixed_swap(swap_type: SwapType, exchange: bool) -> NonstandardSwap:
    return NonstandardSwap(
        swap_type,
        [100.0, 80.0, 60.0],
        _STEPS1,
        _schedule(12),
        [0.025, 0.03, 0.035],
        Thirty360(Convention.BondBasis),
        _schedule(6),
        _EURIBOR,
        [1.0, 1.0, 0.9, 0.9, 1.1, 1.1],
        [0.001] * 6,
        Actual360(),
        exchange,
        exchange,
    )


def _agree(option: FloatFloatSwaption | NonstandardSwaption, expected: dict[str, Any]) -> None:
    tolerance.tight(option.npv(), expected["npv"])
    results = option.additional_results()
    assert ("underlyingValue" in results) == ("underlying" in expected)
    if "underlying" in expected:
        tolerance.tight(results["underlyingValue"], expected["underlying"])
    assert ("probabilities" in results) == ("probabilities" in expected)
    for actual, e in zip(results.get("probabilities", []), expected.get("probabilities", []), strict=True):
        tolerance.tight(actual, e)


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("float/")])
def test_float_float_swaption(name: str) -> None:
    _, kind, swap_type, setting, rebate = name.split("/")
    exercise: Exercise = _FROM_TODAY if _SETTINGS[setting].today else _BERMUDAN
    if rebate == "rebated":
        exercise = _REBATED
    option = FloatFloatSwaption(_float_swap(_TYPES[swap_type], kind), exercise)
    option.set_pricing_engine(_float_engine(setting))
    _agree(option, _CASES[name])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("step/")])
def test_nonstandard_swaption(name: str) -> None:
    _, swap_type, setting, rebate = name.split("/")
    rebated = rebate == "rebated"
    option = NonstandardSwaption(
        _fixed_swap(_TYPES[swap_type], rebated), _REBATED if rebated else _BERMUDAN
    )
    option.set_pricing_engine(_step_engine(setting))
    _agree(option, _CASES[name])


def test_par_yield_curve_settlement_is_refused() -> None:
    cash = (EuropeanExercise(_DATES[0]), SettlementType.Cash, SettlementMethod.ParYieldCurve)
    float_float = FloatFloatSwaption(_float_swap(SwapType.Payer, "ibor"), *cash)
    float_float.set_pricing_engine(_float_engine("plain"))
    with pytest.raises(LibraryException) as e:
        float_float.npv()
    assert str(e.value) == _CASES["refused/float/par yield"]["error"]
    nonstandard = NonstandardSwaption(_fixed_swap(SwapType.Payer, exchange=False), *cash)
    nonstandard.set_pricing_engine(_step_engine("plain"))
    with pytest.raises(LibraryException) as e:
        nonstandard.npv()
    assert str(e.value) == _CASES["refused/step/par yield"]["error"]


# --- calibration baskets --------------------------------------------------


def _volatility() -> ConstantSwaptionVolatility:
    return ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=0.2,
        day_counter=_FIXED,
    )


def _check_basket(basket: list[SwaptionHelper], expected: list[dict[str, Any]]) -> None:
    assert len(basket) == len(expected)
    for helper, e in zip(basket, expected, strict=True):
        swap = helper.underlying_swap()
        assert int(swap.swap_type()) == e["type"]
        assert helper.swaption().exercise().last_date().serial_number() == e["expiry"]
        assert swap.maturity_date().serial_number() == e["maturity"]
        tolerance.tight(swap.nominal(), e["nominal"])
        tolerance.tight(swap.fixed_rate(), e["rate"])
        tolerance.tight(helper.volatility.value(), e["volatility"])


@pytest.mark.parametrize(
    "name", [n for n in _CASES if n.startswith("basket/") and isinstance(_CASES[n], list)]
)
def test_calibration_basket(name: str) -> None:
    _, kind, basket_type, swap_type, rebate = name.split("/")
    naive = basket_type == "naive"
    rebated = rebate == "rebated"
    exercise = _REBATED if rebated else _BERMUDAN
    option: FloatFloatSwaption | NonstandardSwaption
    if kind == "float":
        option = FloatFloatSwaption(_float_swap(_TYPES[swap_type], "fixed"), exercise)
        option.set_pricing_engine(_float_engine("spread" if rebated else "plain"))
    else:
        option = NonstandardSwaption(_fixed_swap(_TYPES[swap_type], exchange=False), exercise)
        option.set_pricing_engine(_step_engine("spread" if rebated else "plain"))
    basket = option.calibration_basket(
        _CMS10,
        _volatility(),
        CalibrationBasketType.Naive if naive else CalibrationBasketType.MaturityStrikeByDeltaGamma,
    )
    _check_basket(basket, _CASES[name])


def _refused_basket(exercise: Exercise, base: SwapIndex) -> str:
    option = NonstandardSwaption(_fixed_swap(SwapType.Payer, exchange=False), exercise)
    option.set_pricing_engine(_step_engine("plain"))
    with pytest.raises(LibraryException) as e:
        option.calibration_basket(base, _volatility())
    return str(e.value)


def test_basket_needs_the_curves_of_the_standard_swap() -> None:
    ten = Period(10, TimeUnit.Years)
    assert (
        _refused_basket(_BERMUDAN, EuriborSwapIsdaFixA(ten))
        == _CASES["basket/no forward curve"]["error"]
    )
    # None selects the forwarding curve for discounting. An empty external curve must fail.
    base = EuriborSwapIsdaFixA(ten, _CURVE, RelinkableYieldTermStructure())
    assert _refused_basket(_BERMUDAN, base) == _CASES["basket/no discount curve"]["error"]


def test_basket_needs_something_to_exercise_into() -> None:
    for day, name in (
        (Date.from_ymd(1, Month.December, 2018), "basket/step/exercised on 2018-12-01"),
        (Date.from_ymd(1, Month.May, 2019), "basket/step/exercised on 2019-05-01"),
    ):
        assert _refused_basket(EuropeanExercise(day), _CMS10) == _CASES[name]["error"]
