"""NonstandardSwap and NonstandardSwaption: the legs, the arguments, and what is refused.

Reference: ``migration-harness/cpp/probes/java/instruments/exotic_swaps_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
from pquantlib.instruments.nonstandard_swap import NonstandardSwap, NonstandardSwapArguments
from pquantlib.instruments.nonstandard_swaption import (
    NonstandardSwaption,
    NonstandardSwaptionArguments,
)
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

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


def _priced(swap: NonstandardSwap) -> dict[str, object]:
    swap.set_pricing_engine(DiscountingSwapEngine(mkt.CURVE))
    calendar = swap.payment_calendar()
    return {
        "arguments": _arguments(swap),
        "payment convention": int(swap.payment_convention()),
        "payment lag": swap.payment_lag(),
        "payment calendar": "" if calendar is None or calendar.empty() else calendar.name(),
        "values": [swap.npv(), swap.leg_npv(0), swap.leg_npv(1), swap.leg_bps(0), swap.leg_bps(1)],
    }


_FLOATING = {"ibor": mkt.EURIBOR6, "overnight": Sofr(mkt.CURVE)}
_CALENDARS: dict[str, Calendar] = {"no calendar": EmptyCalendar(), "UK": UnitedKingdom()}


@pytest.mark.parametrize("name", mkt.names("nonstandard/payments/"))
def test_payment_lag_and_calendar(name: str) -> None:
    _, _, floating, lag, calendar, kind = name.split("/")
    one = kind == "one spread"
    swap = NonstandardSwap(
        SwapType.Payer if one else SwapType.Receiver,
        [100.0, 90.0],
        [100.0, 100.0, 90.0, 85.0],
        mkt.year(),
        [0.02, 0.03],
        _THIRTY,
        mkt.half(),
        _FLOATING[floating],
        0.9 if one else [1.0, 0.0, 0.9, 0.8],
        0.003 if one else [0.0, 0.001, 0.002, 0.003],
        Actual360() if one else Actual365Fixed(),
        one,
        one,
        BusinessDayConvention.Preceding if one else None,
        int(lag.removeprefix("lag ")),
        _CALENDARS[calendar],
    )
    mkt.agree(_priced(swap), mkt.CASES[name])


@pytest.mark.parametrize("floating", _FLOATING)
def test_no_payment_calendar_is_an_empty_one(floating: str) -> None:
    def swap(calendar: Calendar | None) -> NonstandardSwap:
        index = _FLOATING[floating]
        return NonstandardSwap(
            SwapType.Payer,
            _N2,
            _N4,
            mkt.year(),
            _R2,
            _THIRTY,
            mkt.half(),
            index,
            payment_lag=3,
            payment_calendar=calendar,
        )

    without, empty = swap(None), swap(EmptyCalendar())
    assert without.payment_calendar() is None
    assert [c.date() for c in without.fixed_leg()] == [c.date() for c in empty.fixed_leg()]
    assert [c.date() for c in without.floating_leg()] == [c.date() for c in empty.floating_leg()]


def _ois(
    swap_type: SwapType = SwapType.Payer,
    spread: float = 0.0,
    payment_lag: int = 0,
    payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following,
    payment_calendar: Calendar | None = None,
    telescopic_value_dates: bool = False,
    averaging_method: RateAveraging = RateAveraging.Compound,
    lookback_days: int | None = None,
    lockout_days: int = 0,
    apply_observation_shift: bool = False,
    rounding_precision: int | None = None,
) -> OvernightIndexedSwap:
    return OvernightIndexedSwap(
        swap_type,
        50.0,
        mkt.half(),
        0.03,
        Actual360(),
        Sofr(mkt.CURVE),
        spread,
        payment_lag,
        payment_adjustment,
        payment_calendar,
        telescopic_value_dates,
        averaging_method,
        lookback_days,
        lockout_days,
        apply_observation_shift,
        rounding_precision,
    )


def _with_multiple_resets() -> MultipleResetsSwap:
    return MultipleResetsSwap(
        SwapType.Payer,
        50.0,
        mkt.half(),
        0.03,
        _THIRTY,
        mkt.schedule(Period(3, TimeUnit.Months), BusinessDayConvention.ModifiedFollowing),
        mkt.EURIBOR3,
        2,
        0.001,
        payment_lag=3,
        payment_calendar=UnitedKingdom(),
    )


_CONVERTED: dict[str, Callable[[], FixedVsFloatingSwap]] = {
    "a plain OIS": lambda: _ois(spread=0.001),
    "an averaged OIS": lambda: _ois(
        SwapType.Receiver,
        0.001,
        2,
        payment_calendar=Sofr().fixing_calendar(),
        averaging_method=RateAveraging.Simple,
    ),
    # the rounding of the rate is not kept
    "an OIS with a lookback": lambda: _ois(
        payment_lag=2,
        payment_adjustment=BusinessDayConvention.ModifiedFollowing,
        payment_calendar=Sofr().fixing_calendar(),
        lookback_days=1,
        lockout_days=2,
        apply_observation_shift=True,
        rounding_precision=3,
    ),
    "a telescopic OIS": lambda: _ois(telescopic_value_dates=True),
    "a swap with multiple resets": _with_multiple_resets,
}


@pytest.mark.parametrize("name", _CONVERTED)
def test_from_another_swap(name: str) -> None:
    swap = NonstandardSwap.from_swap(_CONVERTED[name]())
    actual = _priced(swap)
    coupon = swap.floating_leg()[0]
    if isinstance(coupon, OvernightIndexedCoupon):
        actual["first coupon"] = {
            "fixing days": coupon.fixing_days(),
            "lockout days": coupon.lockout_days(),
            "observation shift": coupon.apply_observation_shift(),
            "averaging": int(coupon.averaging_method()),
            "value dates": coupon.value_dates(),
            "fixing dates": coupon.fixing_dates(),
            "rate": coupon.rate(),
        }
    mkt.agree(actual, mkt.CASES[f"nonstandard/from {name}"])


def test_from_an_overnight_swap_without_fixings() -> None:
    swap = NonstandardSwap.from_swap(_ois(lookback_days=5))
    mkt.agree(_arguments(swap), mkt.CASES["nonstandard/from an OIS without fixings"])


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
