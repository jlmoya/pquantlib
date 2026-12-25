"""NonstandardSwap and NonstandardSwaption: the legs, the arguments, and what is refused.

Reference: ``migration-harness/cpp/probes/java/instruments/exotic_swaps_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.nonstandard_swap import NonstandardSwap, NonstandardSwapArguments
from pquantlib.instruments.nonstandard_swaption import (
    NonstandardSwaption,
    NonstandardSwaptionArguments,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.time.business_day_convention import BusinessDayConvention

from . import _exotic_swaps_market as mkt

_THIRTY = Thirty360(Convention.BondBasis)
_N4 = [1.0] * 4
_N2 = [1.0] * 2
_R2 = [0.02] * 2


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = mkt.TODAY
    yield
    settings.evaluation_date = before


def _swap(
    fixed_nominal: list[float] = _N2,
    floating_nominal: list[float] = _N4,
    rates: list[float] = _R2,
    gearings: list[float] = _N4,
    spreads: list[float] = _N4,
    exchange: bool = False,
) -> NonstandardSwap:
    return NonstandardSwap(
        SwapType.Payer,
        fixed_nominal,
        floating_nominal,
        mkt.year(),
        rates,
        _THIRTY,
        mkt.half(),
        mkt.EURIBOR6,
        gearings,
        spreads,
        Actual360(),
        exchange,
        exchange,
    )


def _arguments(swap: NonstandardSwap) -> dict[str, object]:
    args = NonstandardSwapArguments()
    swap.setup_arguments(args)
    args.validate()
    values = {k: v for k, v in vars(args).items() if k not in ("legs", "payer", "ibor_index")}
    return {**values, "type": int(args.type)}


_REFUSED: dict[str, Callable[[], object]] = {
    "nonstandard/size/fixed rate": _swap,
    "nonstandard/size/rates": lambda: _swap(rates=[0.01]),
    "nonstandard/size/fixed nominal": lambda: _swap(fixed_nominal=[1.0], rates=[0.01]),
    "nonstandard/size/floating nominal": lambda: _swap(floating_nominal=_N2, gearings=_N2, spreads=_N2),
    "nonstandard/size/spread": lambda: _swap(spreads=[]),
    "nonstandard/size/gearing": lambda: _swap(gearings=[0.01]),
    "nonstandard/spread of many": lambda: _swap().spread(),
    "nonstandard/gearing of many": lambda: _swap().gearing(),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_refused(name: str) -> None:
    mkt.refuse(name, _REFUSED[name])


def test_arguments() -> None:
    gearings, spreads = [1.0, 0.0, 0.9, 0.8], [0.0, 0.001, 0.002, 0.003]
    plain = _swap([100.0, 90.0], [100.0, 95.0, 90.0, 85.0], [0.02, 0.03], gearings, spreads)
    mkt.agree(_arguments(plain), mkt.CASES["nonstandard/filled/plain"])
    exchanged = _swap(
        [100.0, 90.0], [100.0, 100.0, 90.0, 85.0], [0.02, 0.03], gearings, spreads, exchange=True
    )
    mkt.agree(_arguments(exchanged), mkt.CASES["nonstandard/filled/exchanged"])


def test_values() -> None:
    swap = _swap(
        [100.0, 90.0],
        [100.0, 100.0, 90.0, 85.0],
        [0.02, 0.03],
        [1.0, 0.5, 0.9, 0.8],
        [0.0, 0.001, 0.002, 0.003],
        exchange=True,
    )
    swap.set_pricing_engine(DiscountingSwapEngine(mkt.CURVE))
    mkt.agree(
        [swap.npv(), swap.leg_npv(0), swap.leg_npv(1), swap.leg_bps(0), swap.leg_bps(1)],
        mkt.CASES["nonstandard/values"],
    )


def test_one_spread_and_gearing() -> None:
    swap = NonstandardSwap(
        SwapType.Receiver,
        _N2,
        _N4,
        mkt.year(),
        _R2,
        _THIRTY,
        mkt.half(),
        mkt.EURIBOR6,
        0.0,
        0.003,
        Actual360(),
    )
    mkt.agree(
        {
            "spread": swap.spread(),
            "gearing": swap.gearing(),
            "spreads": swap.spreads(),
            "gearings": swap.gearings(),
            "payment convention": int(swap.payment_convention()),
        },
        mkt.CASES["nonstandard/one spread"],
    )


@pytest.mark.parametrize("name", mkt.names("nonstandard/arguments/"))
def test_arguments_of_different_length_are_refused(name: str) -> None:
    args = NonstandardSwapArguments()
    _swap().setup_arguments(args)
    changed = name.removeprefix("nonstandard/arguments/").replace(" ", "_")
    if changed == "ibor_index":
        args.ibor_index = None
    elif changed != "nothing_wrong":
        getattr(args, changed).pop()
    mkt.refuse(name, args.validate)


def _vanilla() -> VanillaSwap:
    return VanillaSwap(
        SwapType.Receiver,
        50.0,
        mkt.year(),
        0.025,
        _THIRTY,
        mkt.half(),
        mkt.EURIBOR6,
        0.004,
        Actual360(),
        BusinessDayConvention.Preceding,
    )


def test_from_a_vanilla_swap() -> None:
    swap = NonstandardSwap.from_swap(_vanilla())
    mkt.agree(
        {
            "arguments": _arguments(swap),
            "spread": swap.spread(),
            "gearing": swap.gearing(),
            "payment convention": int(swap.payment_convention()),
        },
        mkt.CASES["nonstandard/from a vanilla swap"],
    )


# --- the swaption --------------------------------------------------------


def _swaption(
    settlement: SettlementType = SettlementType.Physical,
    method: SettlementMethod = SettlementMethod.PhysicalOTC,
) -> NonstandardSwaption:
    return NonstandardSwaption(_swap(), EuropeanExercise(mkt.START), settlement, method)


def test_swaption_refuses_other_arguments() -> None:
    mkt.refuse(
        "swaption/nonstandard/argument type", lambda: _swaption().setup_arguments(mkt.BareArguments())
    )
    mkt.refuse(
        "swaption/nonstandard/arguments of the swap",
        lambda: _swaption().setup_arguments(NonstandardSwapArguments()),
    )


def test_swaption_needs_an_engine_for_a_basket() -> None:
    mkt.refuse(
        "swaption/nonstandard/engine",
        lambda: _swaption().calibration_basket(mkt.CMS10, mkt.volatility()),
    )


def test_swaption_arguments_are_checked() -> None:
    args = NonstandardSwaptionArguments()
    _swaption().setup_arguments(args)
    args.exercise = None
    mkt.refuse("swaption/nonstandard/no exercise", args.validate)
    _swaption().setup_arguments(args)
    args.swap = None
    mkt.refuse("swaption/nonstandard/no swap", args.validate)
    _swaption(SettlementType.Cash, SettlementMethod.PhysicalOTC).setup_arguments(args)
    mkt.refuse("swaption/nonstandard/method", args.validate)


def test_from_a_swaption() -> None:
    standard = Swaption(
        _vanilla(),
        EuropeanExercise(mkt.START),
        SettlementType.Cash,
        SettlementMethod.CollateralizedCashPrice,
    )
    swaption = NonstandardSwaption.from_swaption(standard)
    mkt.agree(
        {
            "arguments": _arguments(swaption.underlying_swap()),
            "exercise": swaption.exercise().dates(),
            "settlement type": int(swaption.settlement_type()),
            "settlement method": int(swaption.settlement_method()),
        },
        mkt.CASES["swaption/nonstandard/from a swaption"],
    )
