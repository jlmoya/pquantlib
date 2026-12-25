"""FloatFloatSwap and FloatFloatSwaption: the legs, the arguments, and what is refused.

Reference: ``migration-harness/cpp/probes/java/instruments/exotic_swaps_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.interest_rate_index import InterestRateIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.instruments.float_float_swap import FloatFloatSwap, FloatFloatSwapArguments
from pquantlib.instruments.float_float_swaption import (
    FloatFloatSwaption,
    FloatFloatSwaptionArguments,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.time.business_day_convention import BusinessDayConvention

from . import _exotic_swaps_market as mkt

_N4 = [1.0] * 4
_N2 = [1.0] * 2
_SPREAD = SwapSpreadIndex("spread", mkt.CMS10, mkt.CMS2)
_INDEXES: dict[str, InterestRateIndex] = {
    "ibor": mkt.EURIBOR6,
    "cms": mkt.CMS10,
    "cms spread": _SPREAD,
}


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = mkt.TODAY
    yield
    settings.evaluation_date = before


def _swap(
    nominal1: list[float] = _N4,
    nominal2: list[float] = _N2,
    gearing1: list[float] | None = None,
    spread1: list[float] | None = None,
    capped_rate1: list[float | None] | None = None,
    floored_rate1: list[float | None] | None = None,
    gearing2: list[float] | None = None,
    spread2: list[float] | None = None,
    capped_rate2: list[float | None] | None = None,
    floored_rate2: list[float | None] | None = None,
) -> FloatFloatSwap:
    return FloatFloatSwap(
        SwapType.Payer,
        nominal1,
        nominal2,
        mkt.half(),
        mkt.EURIBOR6,
        Actual360(),
        mkt.year(),
        mkt.EURIBOR3,
        Actual365Fixed(),
        True,
        True,
        gearing1 or [],
        spread1 or [],
        capped_rate1 or [],
        floored_rate1 or [],
        gearing2 or [],
        spread2 or [],
        capped_rate2 or [],
        floored_rate2 or [],
    )


def _single(
    index1: InterestRateIndex = mkt.EURIBOR6,
    index2: InterestRateIndex = mkt.EURIBOR3,
    capped_rate1: float | None = None,
    floored_rate1: float | None = None,
    capped_rate2: float | None = None,
    floored_rate2: float | None = None,
    exchange: bool = False,
) -> FloatFloatSwap:
    return FloatFloatSwap(
        SwapType.Receiver,
        100.0,
        80.0,
        mkt.half(),
        index1,
        Actual360(),
        mkt.year(),
        index2,
        Actual365Fixed(),
        exchange,
        exchange,
        0.0,
        0.001,
        capped_rate1,
        floored_rate1,
        2.0,
        -0.002,
        capped_rate2,
        floored_rate2,
    )


def _arguments(swap: FloatFloatSwap) -> dict[str, object]:
    args = FloatFloatSwapArguments()
    swap.setup_arguments(args)
    args.validate()
    values = {k: v for k, v in vars(args).items() if k not in ("legs", "payer", "index1", "index2")}
    return {**values, "type": int(args.type)}


def _steps(plain: bool = False) -> FloatFloatSwap:
    return _swap(
        [100.0, 100.0, 80.0, 50.0],
        [120.0, 60.0],
        gearing1=None if plain else [1.0, 0.0, 0.9, 0.8],
        spread1=[0.001, 0.002, 0.003, 0.004],
        gearing2=None if plain else [1.1, 1.2],
        spread2=[0.01],
    )


_REFUSED: dict[str, Callable[[], object]] = {
    "float/size/nominal1": lambda: _swap(_N2, _N2),
    "float/size/nominal2": lambda: _swap(_N4, _N4),
    "float/size/gearing1": lambda: _swap(gearing1=[0.01]),
    "float/size/gearing2": lambda: _swap(gearing2=[0.01]),
    "float/size/capped rate1": lambda: _swap(capped_rate1=[0.01]),
    "float/size/capped rate2": lambda: _swap(capped_rate2=[0.01]),
    "float/size/floored rate1": lambda: _swap(floored_rate1=[0.01]),
    "float/size/floored rate2": lambda: _swap(floored_rate2=[0.01]),
    "float/size/too many spreads": lambda: _swap(spread1=_N4, spread2=_N4),
    "float/null/capped rate1/first": lambda: _swap(capped_rate1=[0.05, None, 0.05, 0.05]),
    "float/null/capped rate1/later": lambda: _swap(capped_rate1=[None, None, 0.05, None]),
    "float/null/capped rate2/first": lambda: _swap(capped_rate2=[0.04, None]),
    "float/null/capped rate2/later": lambda: _swap(capped_rate2=[None, 0.0425]),
    "float/null/floored rate1/first": lambda: _swap(floored_rate1=[0.05, None, 0.05, 0.05]),
    "float/null/floored rate1/later": lambda: _swap(floored_rate1=[None, None, 0.05, None]),
    "float/null/floored rate2/first": lambda: _swap(floored_rate2=[0.04, None]),
    "float/null/floored rate2/later": lambda: _swap(floored_rate2=[None, 0.0425]),
    "float/index1": lambda: _single(BMAIndex(mkt.CURVE), mkt.EURIBOR3),
    "float/index2": lambda: _single(mkt.EURIBOR3, BMAIndex(mkt.CURVE)),
    "float/no index1": lambda: _single(None, mkt.EURIBOR3),  # pyright: ignore[reportArgumentType]
}


@pytest.mark.parametrize("name", mkt.names("float/size", "float/null", "float/index", "float/no index1"))
def test_refused(name: str) -> None:
    mkt.refuse(name, _REFUSED[name])


@pytest.mark.parametrize("kind", _INDEXES)
def test_arguments_for_each_kind_of_index(kind: str) -> None:
    index = _INDEXES[kind]
    filled = f"float/filled/{kind}"
    mkt.agree(_arguments(_single(index, index)), mkt.CASES[f"{filled}/plain"])
    mkt.agree(
        _arguments(_single(index, index, 0.05, None, 0.06, 0.01, exchange=True)),
        mkt.CASES[f"{filled}/capped and exchanged"],
    )
    mkt.agree(_arguments(_single(index, index, None, 0.01, None, 0.02)), mkt.CASES[f"{filled}/floored"])


def test_arguments_with_steps() -> None:
    mkt.agree(_arguments(_steps()), mkt.CASES["float/steps/arguments"])


def _inspected(swap: FloatFloatSwap) -> dict[str, object]:
    return {
        "nominal1": swap.nominal1(),
        "nominal2": swap.nominal2(),
        "spread1": swap.spread1(),
        "spread2": swap.spread2(),
        "gearing1": swap.gearing1(),
        "gearing2": swap.gearing2(),
        "capped_rate1": swap.capped_rate1(),
        "capped_rate2": swap.capped_rate2(),
        "floored_rate1": swap.floored_rate1(),
        "floored_rate2": swap.floored_rate2(),
    }


def test_inspectors() -> None:
    swap = _single(floored_rate1=0.01, capped_rate2=0.06, exchange=True)
    mkt.agree(_inspected(swap), mkt.CASES["float/inspectors"])
    mkt.agree(_inspected(_steps()), mkt.CASES["float/steps/inspectors"])
    assert swap.index1() is mkt.EURIBOR6
    assert swap.index2() is mkt.EURIBOR3
    assert swap.schedule1().dates == mkt.half().dates
    assert swap.schedule2().dates == mkt.year().dates
    assert swap.day_count1() == Actual360()
    assert swap.day_count2() == Actual365Fixed()


def test_values() -> None:
    swap = _steps(plain=True)
    swap.set_pricing_engine(DiscountingSwapEngine(mkt.CURVE))
    mkt.agree(
        [swap.npv(), swap.leg_npv(0), swap.leg_npv(1), swap.fair_spread1(), swap.fair_spread2()],
        mkt.CASES["float/steps/values"],
    )


def test_payment_conventions() -> None:
    given = FloatFloatSwap(
        SwapType.Payer,
        1.0,
        1.0,
        mkt.half(),
        mkt.EURIBOR6,
        Actual360(),
        mkt.year(),
        mkt.EURIBOR3,
        Actual360(),
        payment_convention1=BusinessDayConvention.Preceding,
        payment_convention2=BusinessDayConvention.Unadjusted,
    )
    taken = _single()
    assert [
        int(c)
        for c in (
            given.payment_convention1(),
            given.payment_convention2(),
            taken.payment_convention1(),
            taken.payment_convention2(),
        )
    ] == mkt.CASES["float/payment conventions"]


@pytest.mark.parametrize("name", mkt.names("float/arguments/"))
def test_arguments_of_different_length_are_refused(name: str) -> None:
    args = FloatFloatSwapArguments()
    _single().setup_arguments(args)
    changed = name.removeprefix("float/arguments/").replace(" ", "_")
    if changed.startswith("index"):
        setattr(args, changed, None)
    elif changed != "nothing_wrong":
        getattr(args, changed).pop()
    mkt.refuse(name, args.validate)


# --- the swaption --------------------------------------------------------


def _swaption(
    settlement: SettlementType = SettlementType.Physical,
    method: SettlementMethod = SettlementMethod.PhysicalOTC,
) -> FloatFloatSwaption:
    return FloatFloatSwaption(_single(), EuropeanExercise(mkt.START), settlement, method)


def test_swaption_refuses_other_arguments() -> None:
    mkt.refuse(
        "swaption/float/argument type", lambda: _swaption().setup_arguments(mkt.BareArguments())
    )
    mkt.refuse(
        "swaption/float/arguments of the swap",
        lambda: _swaption().setup_arguments(FloatFloatSwapArguments()),
    )


def test_swaption_needs_an_engine_for_a_basket() -> None:
    mkt.refuse(
        "swaption/float/engine", lambda: _swaption().calibration_basket(mkt.CMS10, mkt.volatility())
    )


def test_swaption_arguments_are_checked() -> None:
    args = FloatFloatSwaptionArguments()
    _swaption().setup_arguments(args)
    args.exercise = None
    mkt.refuse("swaption/float/no exercise", args.validate)
    _swaption().setup_arguments(args)
    args.swap = None
    mkt.refuse("swaption/float/no swap", args.validate)
    _swaption(method=SettlementMethod.ParYieldCurve).setup_arguments(args)
    mkt.refuse("swaption/float/method", args.validate)


def test_settlement_prints_as_in_cpp() -> None:
    values = (*SettlementType, *SettlementMethod)
    assert ", ".join(str(v) for v in values) == mkt.CASES["swaption/settlement"]
