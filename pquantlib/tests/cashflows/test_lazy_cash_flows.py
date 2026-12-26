"""Cash flows are lazy objects: what their observers see when something changes, and which amounts they keep.

Reference: ``migration-harness/cpp/probes/java/cashflows/lazy_cash_flows_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capflored_inflation_coupon import CappedFlooredYoYInflationCoupon
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon, CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, FloatingRateCouponPricer
from pquantlib.cashflows.cpi_coupon import CPICashFlow, CPICoupon
from pquantlib.cashflows.cpi_coupon_pricer import CPICouponPricer
from pquantlib.cashflows.digital_ibor_coupon import DigitalIborCoupon
from pquantlib.cashflows.dividend import FixedDividend
from pquantlib.cashflows.equity_cashflow import EquityCashFlow, EquityCashFlowPricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.inflation_coupon import InflationCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.multiple_resets_coupon import CompoundingMultipleResetsPricer, MultipleResetsCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.stripped_capped_floored_coupon import StrippedCappedFlooredCoupon
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.yoy_inflation_coupon_pricer import BlackYoYInflationCouponPricer
from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.index import Index
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.cap_floor import Cap
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.capfloor.black_capfloor_engine import BlackCapFloorEngine
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, YieldCurveModel
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import BlackSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/lazy/cash/flows")["cases"]}

_TODAY = Date.from_ymd(16, Month.September, 2015)
_FIXING = Date.from_ymd(17, Month.September, 2015)
_START = Date.from_ymd(21, Month.September, 2015)
_END = Date.from_ymd(21, Month.March, 2016)
_YEAR_END = Date.from_ymd(16, Month.March, 2015)
_CPI_FIXING = Date.from_ymd(1, Month.December, 2014)
_CPI_BASE = Date.from_ymd(1, Month.December, 2013)
_YEAR = Period(1, TimeUnit.Years)
_LAG = Period(3, TimeUnit.Months)
_ADJUST = BusinessDayConvention.ModifiedFollowing
_NOMINAL = 100.0

_Change = Callable[[], object]
_Changes = dict[str, _Change]


class _Counter:
    def __init__(self, *observed: LazyObject | None) -> None:
        self._n = 0
        for subject in observed:
            if subject is not None:
                subject.register_with(self)

    def update(self) -> None:
        self._n += 1

    def take(self) -> int:
        n, self._n = self._n, 0
        return n


@dataclass
class _Subject:
    object: LazyObject
    held: LazyObject | None
    value: Callable[[], float]
    changes: _Changes

    def value_or_error(self) -> float | str:
        try:
            return self.value()
        except LibraryException as e:
            return str(e)


class _Watch:
    def __init__(self, s: _Subject) -> None:
        self._own, self._held = _Counter(s.object), _Counter(s.held)

    def take(self) -> list[int]:
        return [self._own.take(), self._held.take()]


@dataclass
class _Market:
    rate: SimpleQuote = field(default_factory=lambda: SimpleQuote(0.03))
    discount_rate: SimpleQuote = field(default_factory=lambda: SimpleQuote(0.02))
    vol: SimpleQuote = field(default_factory=lambda: SimpleQuote(0.2))

    def __post_init__(self) -> None:
        self.curve = FlatForward(_TODAY, self.rate, Actual365Fixed())
        self.discount = FlatForward(_TODAY, self.discount_rate, Actual365Fixed())

    def optionlet_vol(self) -> ConstantOptionletVolatility:
        return ConstantOptionletVolatility(
            reference_date=_TODAY, calendar=TARGET(), business_day_convention=_ADJUST, volatility=self.vol,
            day_counter=Actual365Fixed(),
        )

    def swaption_vol(self) -> ConstantSwaptionVolatility:
        return ConstantSwaptionVolatility(
            reference_date=_TODAY, calendar=TARGET(), business_day_convention=_ADJUST, volatility=self.vol,
            day_counter=Actual365Fixed(),
        )

    def ibor_pricer(self) -> BlackIborCouponPricer:
        return BlackIborCouponPricer(self.optionlet_vol())

    def overnight_pricer(self) -> BlackCompoundingOvernightIndexedCouponPricer:
        return BlackCompoundingOvernightIndexedCouponPricer(self.optionlet_vol())


def _bump(quote: SimpleQuote) -> _Change:
    return lambda: quote.set_value(1.1 * quote.value())


def _next_day() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = settings.evaluation_date_or_today() + 1


def _new_fixing(index: Index, d: Date, first: float) -> _Change:
    index.add_fixing(d, first, True)
    value = first

    def change() -> None:
        nonlocal value
        value *= 1.1
        index.add_fixing(d, value, True)

    return change


def _cash_flow(flow: CashFlow, held: LazyObject | None = None, changes: _Changes | None = None) -> _Subject:
    return _Subject(
        flow, held, flow.amount,
        {**(changes or {}), "deep update": flow.deep_update, "update": flow.update, "evaluation date": _next_day},
    )


def _floating(
    coupon: FloatingRateCoupon,
    held: LazyObject | None,
    m: _Market,
    new_pricer: Callable[[], FloatingRateCouponPricer],
    changes: _Changes | None = None,
) -> _Subject:
    pricer = new_pricer()
    coupon.set_pricer(pricer)
    index = coupon.index()
    assert isinstance(index, Index)
    return _cash_flow(coupon, held, {
        **(changes or {}),
        "curve": _bump(m.rate),
        "volatility": _bump(m.vol),
        "pricer notifies": pricer.update,
        "pricer": lambda: coupon.set_pricer(new_pricer()),
        "fixing": _new_fixing(index, _FIXING, 0.05),
    })


def _ibor(m: _Market, start: Date = _START, end: Date = _END) -> IborCoupon:
    return IborCoupon(end, _NOMINAL, start, end, 2, Euribor6M(m.curve))


def _overnight(m: _Market) -> OvernightIndexedCoupon:
    end = Date.from_ymd(17, Month.December, 2015)
    return OvernightIndexedCoupon(end, _NOMINAL, _FIXING, end, Sofr(m.curve))


def _ibor_coupon() -> _Subject:
    m = _Market()
    coupon = _ibor(m)
    return _floating(coupon, None, m, m.ibor_pricer, {"no pricer": lambda: coupon.set_pricer(None)})


def _capped() -> _Subject:
    m = _Market()
    coupon = _ibor(m)
    return _floating(CappedFlooredCoupon(coupon, 0.035, 0.02), coupon, m, m.ibor_pricer, {
        "held coupon": coupon.update,
        "pricer of the held coupon": lambda: coupon.set_pricer(m.ibor_pricer()),
    })


def _digital() -> _Subject:
    m = _Market()
    coupon = _ibor(m)
    digital = DigitalIborCoupon(coupon, 0.035, PositionType.Long, False, 0.01, 0.02)
    return _floating(digital, coupon, m, m.ibor_pricer, {"held coupon": coupon.update})


def _stripped() -> _Subject:
    m = _Market()
    capped = CappedFlooredCoupon(_ibor(m), 0.035, 0.02)
    return _floating(StrippedCappedFlooredCoupon(capped), capped, m, m.ibor_pricer, {"held coupon": capped.update})


def _overnight_coupon() -> _Subject:
    m = _Market()
    return _floating(_overnight(m), None, m, m.overnight_pricer)


def _capped_overnight(naked: bool = False, forwarding: bool = False) -> _Subject:
    m = _Market()
    coupon = _overnight(m)
    capped = CappedFlooredOvernightIndexedCoupon(coupon, 0.035, None if naked else 0.02, naked)
    if forwarding:
        capped.always_forward_notifications()
    return _floating(capped, coupon, m, m.overnight_pricer, {"held coupon": coupon.update})


def _cms(linear: bool) -> _Subject:
    m = _Market()
    reversion = SimpleQuote(0.02)
    coupon = CmsCoupon(
        _END, _NOMINAL, _START, _END, 2, EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), m.curve)
    )
    changes: _Changes = {"mean reversion": _bump(reversion)}
    if linear:
        changes["discount"] = _bump(m.discount_rate)
        return _floating(
            coupon, None, m, lambda: LinearTsrPricer(m.swaption_vol(), reversion, m.discount), changes
        )
    return _floating(
        coupon, None, m,
        lambda: AnalyticHaganPricer(m.swaption_vol(), YieldCurveModel.ParallelShifts, reversion), changes,
    )


def _multiple_resets() -> _Subject:
    m = _Market()
    resets = Schedule([_START, Date.from_ymd(21, Month.December, 2015), _END])
    coupon = MultipleResetsCoupon(_END, _NOMINAL, resets, 2, Euribor3M(m.curve))
    return _floating(coupon, None, m, CompoundingMultipleResetsPricer)


def _uk_rpi() -> UKRPI:
    index = UKRPI()
    index.add_fixing(_CPI_BASE, 250.0, True)
    return index


def _yoy_pricer() -> BlackYoYInflationCouponPricer:
    return BlackYoYInflationCouponPricer(None, ConstantYoYOptionletVolatility(
        vol=0.1, settlement_days=0, calendar=TARGET(), business_day_convention=_ADJUST,
        day_counter=Actual365Fixed(), observation_lag=_LAG, frequency=Frequency.Monthly,
        index_is_interpolated=False,
    ))


def _yoy_coupon(index: YoYInflationIndex, end: Date) -> YoYInflationCoupon:
    return YoYInflationCoupon(
        end, _NOMINAL, end - _YEAR, end, 0, index, _LAG, InterpolationType.Flat, Actual365Fixed()
    )


def _yoy(capped: bool, wrapped: bool) -> _Subject:
    zero = _uk_rpi()
    index = YoYInflationIndex.from_underlying(zero)
    underlying = _yoy_coupon(index, _YEAR_END)
    changes: _Changes = {"fixing": _new_fixing(zero, _CPI_FIXING, 255.0)}

    def finish(coupon: InflationCoupon, held: LazyObject | None) -> _Subject:
        pricer = _yoy_pricer()
        coupon.set_pricer(pricer)
        changes["pricer notifies"] = pricer.update
        changes["pricer"] = lambda: coupon.set_pricer(_yoy_pricer())
        return _cash_flow(coupon, held, changes)

    if not capped:
        return finish(underlying, None)
    if wrapped:
        return finish(CappedFlooredYoYInflationCoupon.from_underlying(underlying, 0.03), underlying)
    return finish(
        CappedFlooredYoYInflationCoupon(
            _YEAR_END, _NOMINAL, _YEAR_END - _YEAR, _YEAR_END, 0, index, _LAG, InterpolationType.Flat,
            Actual365Fixed(), 1.0, 0.0, 0.03,
        ),
        None,
    )


def _cpi_coupon() -> _Subject:
    index = _uk_rpi()
    coupon = CPICoupon(
        _YEAR_END, _NOMINAL, _YEAR_END - _YEAR, _YEAR_END, index, _LAG, InterpolationType.Flat, Actual365Fixed(),
        0.02, base_cpi=250.0,
    )
    pricer = CPICouponPricer()
    coupon.set_pricer(pricer)
    return _cash_flow(coupon, None, {
        "fixing": _new_fixing(index, _CPI_FIXING, 255.0),
        "pricer notifies": pricer.update,
        "pricer": lambda: coupon.set_pricer(CPICouponPricer()),
    })


def _cpi_cash_flow() -> _Subject:
    index = _uk_rpi()
    flow = CPICashFlow(_NOMINAL, index, Date(), 250.0, _YEAR_END, _LAG, InterpolationType.Flat, _YEAR_END)
    return _cash_flow(flow, None, {"fixing": _new_fixing(index, _CPI_FIXING, 255.0)})


def _zero_inflation() -> _Subject:
    index = _uk_rpi()
    flow = ZeroInflationCashFlow(
        _NOMINAL, index, InterpolationType.Flat, _YEAR_END - _YEAR, _YEAR_END, _LAG, _YEAR_END
    )
    return _cash_flow(flow, None, {"fixing": _new_fixing(index, _CPI_FIXING, 255.0)})


class _RatioPricer(EquityCashFlowPricer):
    def initialize(self, cash_flow: EquityCashFlow) -> None:
        self._index = cash_flow.index()
        self._base_date, self._fixing_date = cash_flow.base_date(), cash_flow.fixing_date()

    def price(self) -> float:
        assert self._index is not None
        return self._index.fixing(self._fixing_date) / self._index.fixing(self._base_date)


def _equity(with_pricer: bool) -> _Subject:
    m = _Market()
    spot = SimpleQuote(100.0)
    index = EquityIndex("eqIndex", TARGET(), EURCurrency(), m.curve, None, spot)
    changes: _Changes = {
        "fixing": _new_fixing(index, _TODAY, 100.0), "curve": _bump(m.rate), "spot": _bump(spot)
    }
    flow = EquityCashFlow(_NOMINAL, index, _TODAY, _END, _END)
    if with_pricer:
        pricer = _RatioPricer()
        flow.set_pricer(pricer)
        changes["pricer notifies"] = pricer.update
        changes["pricer"] = lambda: flow.set_pricer(_RatioPricer())
        changes["no pricer"] = lambda: flow.set_pricer(None)
    return _cash_flow(flow, None, changes)


def _fixed_rate() -> FixedRateCoupon:
    rate = InterestRate(0.03, Actual365Fixed(), Compounding.Simple, Frequency.Annual)
    return FixedRateCoupon(_END, _NOMINAL, rate, _START, _END)


def _instrument(
    instrument: Instrument, held: LazyObject, m: _Market, changes: _Changes | None = None
) -> _Subject:
    return _Subject(instrument, held, instrument.npv, {
        **(changes or {}),
        "deep update": instrument.deep_update,
        "update": instrument.update,
        "evaluation date": _next_day,
        "curve": _bump(m.rate),
        "discount": _bump(m.discount_rate),
    })


def _make_swap(m: _Market) -> VanillaSwap:
    swap = MakeVanillaSwap(Period(2, TimeUnit.Years), Euribor6M(m.curve), 0.03, _YEAR).build()
    swap.set_pricing_engine(DiscountingSwapEngine(m.discount))
    return swap


def _schedule() -> Schedule:
    return Schedule.from_rule(
        _START, Date.from_ymd(21, Month.September, 2017), Period(6, TimeUnit.Months), TARGET(), _ADJUST, _ADJUST,
        DateGeneration.Backward, False,
    )


def _floater(m: _Market) -> FloatingRateBond:
    bond = FloatingRateBond(2, _NOMINAL, _schedule(), Euribor6M(m.curve), Actual360())
    bond.set_pricing_engine(DiscountingBondEngine(m.discount))
    return bond


def _swap() -> _Subject:
    m = _Market()
    swap = _make_swap(m)
    return _instrument(swap, swap.leg(1)[0], m)


def _swaption() -> _Subject:
    m = _Market()
    swap = _make_swap(m)
    swaption = Swaption(swap, EuropeanExercise(Date.from_ymd(16, Month.September, 2016)))
    swaption.set_pricing_engine(BlackSwaptionEngine(m.discount, m.vol))
    return _instrument(
        swaption, swap, m, {"volatility": _bump(m.vol), "deep update of the swap": swap.deep_update}
    )


def _cap() -> _Subject:
    m = _Market()
    leg = IborLeg(_schedule(), Euribor6M(m.curve)).with_notionals(_NOMINAL).build()
    cap = Cap(leg, [0.03])
    cap.set_pricing_engine(BlackCapFloorEngine(m.discount, m.vol))
    return _instrument(cap, leg[0], m, {"volatility": _bump(m.vol)})


def _floating_bond() -> _Subject:
    m = _Market()
    bond = _floater(m)
    return _instrument(bond, bond.cashflows()[0], m)


def _fixed_bond() -> _Subject:
    m = _Market()
    bond = FixedRateBond(2, _NOMINAL, _schedule(), [0.03], Actual360())
    bond.set_pricing_engine(DiscountingBondEngine(m.discount))
    return _instrument(bond, bond.cashflows()[0], m)


def _composite() -> _Subject:
    m = _Market()
    swap = _make_swap(m)
    composite = CompositeInstrument()
    composite.add(swap)
    composite.subtract(_floater(m), 0.5)
    return _instrument(composite, swap, m)


_MAKERS: dict[str, Callable[[], _Subject]] = {
    "simple cash flow": lambda: _cash_flow(SimpleCashFlow(_NOMINAL, _END)),
    "fixed dividend": lambda: _cash_flow(FixedDividend(_NOMINAL, _END)),
    "fixed-rate coupon": lambda: _cash_flow(_fixed_rate()),
    "Ibor coupon": _ibor_coupon,
    "capped Ibor coupon": _capped,
    "digital Ibor coupon": _digital,
    "stripped capped Ibor coupon": _stripped,
    "overnight coupon": _overnight_coupon,
    "capped overnight coupon": _capped_overnight,
    "naked cap on an overnight coupon": lambda: _capped_overnight(naked=True),
    "forwarding capped overnight coupon": lambda: _capped_overnight(forwarding=True),
    "CMS coupon": lambda: _cms(linear=False),
    "CMS coupon with a linear pricer": lambda: _cms(linear=True),
    "multiple resets coupon": _multiple_resets,
    "year-on-year coupon": lambda: _yoy(capped=False, wrapped=False),
    "capped year-on-year coupon around another": lambda: _yoy(capped=True, wrapped=True),
    "capped year-on-year coupon on its own": lambda: _yoy(capped=True, wrapped=False),
    "CPI coupon": _cpi_coupon,
    "CPI cash flow": _cpi_cash_flow,
    "zero inflation cash flow": _zero_inflation,
    "equity cash flow": lambda: _equity(with_pricer=False),
    "equity cash flow with a pricer": lambda: _equity(with_pricer=True),
    "swap": _swap,
    "swaption": _swaption,
    "cap": _cap,
    "floating-rate bond": _floating_bond,
    "fixed-rate bond": _fixed_bond,
    "composite": _composite,
}


def _reset(fixed: bool = False) -> None:
    ObservableSettings().evaluation_date = _FIXING + 1 if fixed else _TODAY
    curve = _Market().curve
    for index in (Euribor6M(curve), Sofr(curve), EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), curve)):
        index.add_fixing(_FIXING, 0.05, True)


def _check(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Counts, flags and messages are equal, numbers agree to the last digits."""
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if isinstance(value, float) and isinstance(actual[name], float):
            tolerance.tight(actual[name], value, reason=name)
        else:
            assert actual[name] == value, name


def _steps(s: _Subject, change: _Change) -> dict[str, Any]:
    watch = _Watch(s)
    seen: dict[str, Any] = {}
    change()
    seen["never calculated"] = watch.take()
    seen["value"] = s.value_or_error()
    seen["value seen"] = watch.take()
    change()
    seen["calculated"] = watch.take()
    change()
    seen["not calculated since"] = watch.take()
    seen["next value"] = s.value_or_error()
    watch.take()
    change()
    seen["calculated again"] = watch.take()
    seen["last value"] = s.value_or_error()
    return seen


_STEPS = [tuple(name.split(": ")) for name, e in _CASES.items() if "calculated again" in e]


@pytest.mark.parametrize(("name", "change"), _STEPS)
def test_change(name: str, change: str) -> None:
    # a new fixing only matters once it is in the past
    _reset(fixed=change == "fixing")
    s = _MAKERS[name]()
    _check(_steps(s, s.changes[change]), _CASES[f"{name}: {change}"])


@pytest.mark.parametrize("name", [n.removeprefix("failed: ") for n in _CASES if n.startswith("failed: ")])
def test_failed_calculation(name: str) -> None:
    _reset()
    s = _MAKERS[name]()
    watch = _Watch(s)
    assert isinstance(s.object, FloatingRateCoupon)
    index = s.object.index()
    assert isinstance(index, Index)
    seen: dict[str, Any] = {"first value": s.value_or_error()}
    ObservableSettings().evaluation_date = _FIXING + 2
    index.clear_fixings()
    seen["fixing gone"] = watch.take()
    seen["value without fixing"] = s.value_or_error()
    index.add_fixing(_FIXING, 0.05)
    seen["fixing back"] = watch.take()
    index.add_fixing(_FIXING, 0.05)
    seen["fixing repeated"] = watch.take()
    if "overnight" in name:
        index.add_fixing(_FIXING + 1, 0.05)
    seen["value with fixing"] = s.value_or_error()
    _check(seen, _CASES[f"failed: {name}"])


def test_pricer_of_two_ibor_coupons() -> None:
    """A kept rate does not ask the pricer, which stays with the coupon that asked last."""
    _reset()
    m = _Market()
    first, second = _ibor(m), _ibor(m, _END, Date.from_ymd(21, Month.September, 2016))
    pricer = m.ibor_pricer()
    digital = DigitalIborCoupon(first, 0.03, PositionType.Long, False, 0.01, 0.03)
    digital.set_pricer(pricer)
    capped = CappedFlooredCoupon(first, 0.03)
    second.set_pricer(pricer)
    seen: dict[str, Any] = {
        "call": digital.call_option_rate(),
        "put": digital.put_option_rate(),
        "digital": digital.rate(),
        "capped": capped.rate(),
        "second": second.rate(),
        "call after another coupon": digital.call_option_rate(),
        "put after another coupon": digital.put_option_rate(),
        "digital after another coupon": digital.rate(),
        "capped after another coupon": capped.rate(),
    }
    capped.update()
    digital.update()
    seen["capped updated after another coupon"] = capped.rate()
    seen["digital updated after another coupon"] = digital.rate()
    capped.deep_update()
    seen["capped deeply updated"] = capped.rate()
    second.update()
    second.rate()
    digital.deep_update()
    seen["digital deeply updated"] = digital.rate()
    _check(seen, _CASES["one pricer for two Ibor coupons"])


def test_pricer_of_two_capped_yoy_coupons() -> None:
    _reset()
    zero = UKRPI()
    for d, value in ((Date.from_ymd(1, Month.December, 2012), 240.0), (_CPI_BASE, 250.0), (_CPI_FIXING, 265.0)):
        zero.add_fixing(d, value, True)
    index = YoYInflationIndex.from_underlying(zero)
    pricer = _yoy_pricer()

    def capped(end: Date) -> CappedFlooredYoYInflationCoupon:
        coupon = CappedFlooredYoYInflationCoupon.from_underlying(_yoy_coupon(index, end), 0.03)
        coupon.set_pricer(pricer)
        return coupon

    first, second = capped(_YEAR_END - _YEAR), capped(_YEAR_END)
    seen: dict[str, Any] = {
        "first": first.rate(), "second": second.rate(), "first again": first.rate(), "second again": second.rate()
    }
    first.update()
    seen["first updated"] = first.rate()
    first.deep_update()
    seen["first deeply updated"] = first.rate()
    _check(seen, _CASES["one pricer for two capped year-on-year coupons"])


def test_volatilities_of_a_capped_overnight_coupon() -> None:
    _reset()
    m = _Market()
    capped = CappedFlooredOvernightIndexedCoupon(_overnight(m), 0.035, 0.02)
    pricer = m.overnight_pricer()
    capped.set_pricer(pricer)
    calculated = [capped.is_calculated()]
    seen: dict[str, Any] = {
        "caplet volatility": capped.effective_caplet_volatility(),
        "floorlet volatility": capped.effective_floorlet_volatility(),
    }
    seen["calculated by the caplet volatility"] = [*calculated, capped.is_calculated()]
    other = CappedFlooredOvernightIndexedCoupon(_overnight(m), 0.01, 0.005)
    other.set_pricer(pricer)
    other.rate()
    seen["caplet volatility after another coupon"] = capped.effective_caplet_volatility()
    _check(seen, _CASES["volatilities of a capped overnight coupon"])


def test_what_calculates() -> None:
    _reset()
    d = Date.from_ymd(1, Month.December, 2015)
    m = _Market()
    seen: dict[str, Any] = {}

    def calculated(name: str, flow: CashFlow, f: _Change) -> None:
        f()
        seen[name] = flow.is_calculated()

    fixed = _fixed_rate()
    calculated("accrued amount of a fixed-rate coupon", fixed, lambda: fixed.accrued_amount(d))
    calculated("rate of a fixed-rate coupon", fixed, fixed.rate)
    calculated("amount of a fixed-rate coupon", fixed, fixed.amount)
    ibor, adjusted = _ibor(m), _ibor(m)
    ibor.set_pricer(BlackIborCouponPricer())
    adjusted.set_pricer(BlackIborCouponPricer())
    calculated("fixing of an Ibor coupon", ibor, ibor.index_fixing)
    calculated("accrued amount of an Ibor coupon", ibor, lambda: ibor.accrued_amount(d))
    calculated("adjusted fixing of an Ibor coupon", adjusted, adjusted.adjusted_fixing)
    overnight = _overnight(m)
    calculated("accrued amount of an overnight coupon", overnight, lambda: overnight.accrued_amount(d))
    calculated("amount of an overnight coupon", overnight, overnight.amount)
    simple = SimpleCashFlow(_NOMINAL, _END)
    calculated("amount of a simple cash flow", simple, simple.amount)
    _check(seen, _CASES["calculated"])
