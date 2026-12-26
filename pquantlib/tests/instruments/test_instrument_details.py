"""What instruments listen to, which results they keep, and a few messages that no other test has.

Reference: ``migration-harness/cpp/probes/java/instruments/instrument_details_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.yoy_inflation_leg import YoYInflationLeg
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import THBCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency, PLNCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.asset_swap import AssetSwap
from pquantlib.instruments.bma_swap import BMASwap
from pquantlib.instruments.bond_forward import BondForward
from pquantlib.instruments.bonds.amortizing_fixed_rate_bond import sinking_notionals
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.cap_floor import Cap
from pquantlib.instruments.cds_option import CdsOption
from pquantlib.instruments.claim import FaceValueClaim
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.const_notional_cross_currency_swap import (
    ConstNotionalCrossCurrencySwap,
    ConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.instruments.cpi_swap import CPISwap
from pquantlib.instruments.credit_default_swap import (
    CreditDefaultSwap,
    CreditDefaultSwapArguments,
    ProtectionSide,
)
from pquantlib.instruments.equity_total_return_swap import EquityTotalReturnSwap
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.instruments.instrument import Instrument, InstrumentResults
from pquantlib.instruments.irregular_swap import IrregularSwap
from pquantlib.instruments.irregular_swaption import IrregularSwaption
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.multi_asset_option import MultiAssetOption, MultiAssetOptionResults
from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.overnight_index_future import OvernightIndexFuture
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.stock import Stock
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.yoy_inflation_capfloor import YoYInflationCap
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.instruments.zero_coupon_swap import ZeroCouponSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.position import PositionType
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

type _Subjects = Mapping[str, Observable]
type _Flows = Mapping[str, Sequence[CashFlow]]

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/instrument/details")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_START = Date.from_ymd(18, Month.September, 2015)
_END = Date.from_ymd(18, Month.September, 2017)
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_THIRTY360 = Thirty360(Convention.BondBasis)
_ACT360 = Actual360()
_ACT365 = Actual365Fixed()
_LAG = Period(3, TimeUnit.Months)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _schedule(months: int) -> Schedule:
    return Schedule.from_rule(
        _START, _END, _months(months), TARGET(), _MODIFIED, _MODIFIED, DateGeneration.Backward, False
    )


_ANNUAL, _SEMIANNUAL, _QUARTERLY = _schedule(12), _schedule(6), _schedule(3)


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _attempt(f: Callable[[], object]) -> object:
    try:
        return f()
    except LibraryException as e:
        return {"error": str(e)}


# --- messages ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "currency"), [("PLN", PLNCurrency()), ("THB", THBCurrency()), ("none", Currency())]
)
def test_make_vanilla_swap_without_a_default(name: str, currency: Currency) -> None:
    curve = FlatForward.from_rate(_TODAY, 0.03, _ACT365)
    index = IborIndex("Index", _months(6), 2, currency, TARGET(), _MODIFIED, False, _ACT360, curve)
    make = MakeVanillaSwap(Period(5, TimeUnit.Years), index, 0.03)

    assert _attempt(make.build) == _CASES[f"message/make vanilla swap/tenor/{name}"]
    make.with_fixed_leg_tenor(Period(1, TimeUnit.Years))
    actual = _attempt(make.build)
    expected = _CASES[f"message/make vanilla swap/day counter/{name}"]
    assert isinstance(actual, VanillaSwap) if expected == "no error" else actual == expected


def test_cds_option_refuses_the_carriers_of_others() -> None:
    cds = CreditDefaultSwap(ProtectionSide.Buyer, 100.0, 0.01, _QUARTERLY, _FOLLOWING, _ACT360)
    option = CdsOption(cds, EuropeanExercise(_START))
    assert (
        _attempt(lambda: option.setup_arguments(CreditDefaultSwapArguments()))
        == _CASES["message/cds option/arguments"]
    )
    assert _attempt(lambda: option.fetch_results(InstrumentResults())) == _CASES["message/cds option/results"]


def test_multi_asset_option_wants_greeks() -> None:
    option = MultiAssetOption(PlainVanillaPayoff(OptionType.Call, 100.0), EuropeanExercise(_END))
    expected = _CASES["message/multi-asset option/results"]
    assert _attempt(lambda: option.fetch_results(InstrumentResults())) == expected
    assert _CASES["message/multi-asset option/results with greeks"] == "no error"
    option.fetch_results(MultiAssetOptionResults())


@pytest.mark.parametrize("units", [TimeUnit.Hours, TimeUnit.Minutes, TimeUnit.Seconds])
def test_sinking_notionals_name_a_unit_by_its_number(units: TimeUnit) -> None:
    actual = _attempt(lambda: sinking_notionals(Period(48, units), Frequency.Monthly, 0.05, 100.0))
    assert actual == _CASES[f"message/sinking notionals/{int(units)}"]


@pytest.mark.parametrize(("name", "last"), [("a date", _TODAY), ("no date", Date())])
def test_american_exercise_until_one_date(name: str, last: Date) -> None:
    exercise = AmericanExercise(last)
    assert [d.serial_number() for d in exercise.dates()] == _CASES[f"american exercise/{name}"]


# --- results ----------------------------------------------------------------------------------------------------------


class _Component(Instrument):
    """A value that the test chooses, and an end that the test chooses."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self._value = value
        self._over = False

    def is_expired(self) -> bool:
        return self._over

    def _perform_calculations(self) -> None:
        self._npv = self._value

    def set_over(self, over: bool) -> None:
        self._over = over
        self.update()


def _results(instrument: Instrument) -> dict[str, object]:
    return {
        "NPV": _attempt(instrument.npv),
        "errorEstimate": _attempt(instrument.error_estimate),
        "valuationDate": _attempt(instrument.valuation_date),
        "additionalResults": _attempt(lambda: len(instrument.additional_results())),
    }


def test_stock() -> None:
    assert _results(Stock(SimpleQuote(10.0))) == _CASES["stock"]
    assert _results(Stock(None)) == _CASES["stock without quote"]


def test_composite_instrument() -> None:
    parts = [(1.0e16, 1.0), (1.0, 1.0), (1.0, 1.0), (1.0e16, -1.0), (0.1, 3.0)]
    composite = CompositeInstrument()
    components = [_Component(value) for value, _ in parts]
    for component, (_, multiplier) in zip(components, parts, strict=True):
        composite.add(component, multiplier)

    assert _results(composite) == _CASES["composite/alive"]
    for component in components:
        component.set_over(True)
    assert _results(composite) == _CASES["composite/expired"]
    for component in components:
        component.set_over(False)
    assert _results(composite) == _CASES["composite/alive again"]


class _ValueOnly(ConstNotionalCrossCurrencySwapEngine):
    """An engine for swaps in several currencies that knows the value only."""

    def calculate(self) -> None:
        self._results.value = 7.0


def test_results_in_the_currency_of_the_leg() -> None:
    first = FixedRateLeg(_ANNUAL).with_notionals(100.0).with_coupon_rates(0.02, _THIRTY360).build()
    second = FixedRateLeg(_ANNUAL).with_notionals(110.0).with_coupon_rates(0.03, _THIRTY360).build()
    swap = ConstNotionalCrossCurrencySwap.from_legs_and_currencies(first, EURCurrency(), second, USDCurrency())

    def check(name: str) -> None:
        actual: dict[str, object] = {}
        for i in range(3):
            actual[f"NPV {i}"] = _attempt(lambda i=i: swap.in_ccy_leg_npv(i))
            actual[f"BPS {i}"] = _attempt(lambda i=i: swap.in_ccy_leg_bps(i))
            actual[f"discount {i}"] = _attempt(lambda i=i: swap.npv_date_discounts(i))
        expected = _CASES[f"in the currency of the leg/{name}"]
        assert actual == {key: None if value == "null" else value for key, value in expected.items()}

    check("no engine")
    swap.set_pricing_engine(_ValueOnly())
    check("engine without them")
    ObservableSettings().evaluation_date = _END + 10
    check("expired")


# --- what an instrument listens to ------------------------------------------------------------------------------------


class _Listener:
    """How often it was told of a change."""

    def __init__(self) -> None:
        self.heard = 0

    def update(self) -> None:
        self.heard += 1


class _Market:
    """The indexes and the instruments that several cases share."""

    def __init__(self) -> None:
        self.curve = FlatForward.from_rate(_TODAY, 0.03, _ACT365)
        self.euribor = Euribor(_months(6), self.curve)
        self.euribor3m = Euribor(_months(3), self.curve)
        self.sofr = Sofr(self.curve)
        self.ukrpi = UKRPI()
        self.yoy = YoYInflationIndex.from_underlying(self.ukrpi)
        self.fixed_leg = FixedRateLeg(_ANNUAL).with_notionals(100.0).with_coupon_rates(0.02, _THIRTY360).build()
        self.floating_leg: list[CashFlow] = (
            IborLeg(_SEMIANNUAL, self.euribor).with_notionals(100.0).with_payment_day_counter(_ACT360).build()
        )
        self.bond = FixedRateBond(2, 100.0, _ANNUAL, [0.04], _THIRTY360)
        self.vanilla = VanillaSwap(
            SwapType.Payer, 100.0, _ANNUAL, 0.025, _THIRTY360, _SEMIANNUAL, self.euribor, 0.0, _ACT360
        )

    def irregular(self) -> IrregularSwap:
        return IrregularSwap(SwapType.Payer, self.fixed_leg, self.floating_leg)


def _legs(swap: Swap) -> _Flows:
    return {f"leg {i}": swap.leg(i) for i in range(swap.number_of_legs())}


def _always(instrument: Instrument) -> Instrument:
    """C++ asks the shared instruments for this in an earlier case of the probe."""
    instrument.always_forward_notifications()
    return instrument


def _swap_of_two_legs(m: _Market) -> tuple[Swap, _Subjects]:
    return Swap.from_legs(m.fixed_leg, m.floating_leg), {"index": m.euribor}


def _swap_of_many_legs(m: _Market) -> tuple[Swap, _Subjects]:
    return Swap.from_multi([m.fixed_leg, m.floating_leg], [True, False]), {"index": m.euribor}


def _overnight_indexed_swap(m: _Market) -> tuple[Swap, _Subjects]:
    return OvernightIndexedSwap(SwapType.Payer, 100.0, _ANNUAL, 0.025, _ACT360, m.sofr), {"index": m.sofr}


def _multiple_resets_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = MultipleResetsSwap(SwapType.Payer, 100.0, _ANNUAL, 0.025, _THIRTY360, _QUARTERLY, m.euribor3m, 2)
    return swap, {"index": m.euribor3m}


def _zero_coupon_swap_payment(m: _Market) -> tuple[Swap, _Subjects]:
    return ZeroCouponSwap(SwapType.Payer, 100.0, _START, _END, 5.0, m.euribor, TARGET()), {"index": m.euribor}


def _zero_coupon_swap_rate(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ZeroCouponSwap(
        SwapType.Payer, 100.0, _START, _END, 0.02, m.euribor, TARGET(), fixed_day_counter=_ACT365
    )
    return swap, {"index": m.euribor}


def _bma_swap(m: _Market) -> tuple[Swap, _Subjects]:
    libor, bma = USDLibor(_months(3), m.curve), BMAIndex(m.curve)
    swap = BMASwap(
        SwapType.Payer, 100.0, _QUARTERLY, 0.75, 0.001, libor, _ACT360, _QUARTERLY, bma, _ACT360
    )
    return swap, {"index": libor, "other index": bma}


def _float_float_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = FloatFloatSwap(
        SwapType.Payer, 100.0, 100.0, _SEMIANNUAL, m.euribor, _ACT360, _QUARTERLY, m.euribor3m, _ACT360
    )
    return swap, {"index": m.euribor, "other index": m.euribor3m}


def _asset_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = AssetSwap(True, m.bond, 98.5, m.euribor, 0.001, floating_day_count=_ACT360, par_asset_swap=True)
    return swap, {"index": m.euribor, "bond": m.bond}


def _cpi_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = CPISwap(
        type_=SwapType.Payer, nominal=100.0, subtract_inflation_nominal=True, spread=0.001, float_day_count=_ACT360,
        float_schedule=_SEMIANNUAL, float_payment_roll=_MODIFIED, fixing_days=2, float_index=m.euribor,
        fixed_rate=0.01, base_cpi=290.0, fixed_day_count=_ACT365, fixed_schedule=_ANNUAL,
        fixed_payment_roll=_MODIFIED, observation_lag=_LAG, fixed_index=m.ukrpi,
    )
    return swap, {"index": m.euribor, "other index": m.ukrpi}


def _year_on_year_inflation_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = YearOnYearInflationSwap(
        type_=SwapType.Payer, nominal=100.0, fixed_schedule=_ANNUAL, fixed_rate=0.025, fixed_day_count=_ACT365,
        yoy_schedule=_ANNUAL, yoy_index=m.yoy, observation_lag=_LAG, interpolation=InterpolationType.Flat,
        spread=0.001, yoy_day_count=_ACT365, payment_calendar=UnitedKingdom(),
    )
    return swap, {"index": m.yoy}


def _zero_coupon_inflation_swap(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ZeroCouponInflationSwap(
        type_=SwapType.Payer, nominal=100.0, start_date=_START, maturity=_END, fix_calendar=UnitedKingdom(),
        fix_convention=_MODIFIED, day_counter=_ACT365, fixed_rate=0.03, index=m.ukrpi, observation_lag=_LAG,
        observation_interpolation=InterpolationType.Flat,
    )
    return swap, {"index": m.ukrpi}


def _equity_total_return_swap(m: _Market) -> tuple[Swap, _Subjects]:
    equity = EquityIndex("equity", TARGET(), EURCurrency(), m.curve)
    swap = EquityTotalReturnSwap.with_ibor_index(
        SwapType.Payer, 100.0, _SEMIANNUAL, equity, m.euribor, _ACT360, 0.001
    )
    return swap, {"index": m.euribor, "other index": equity}


def _cross_currency_two_legs(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ConstNotionalCrossCurrencySwap.from_legs_and_currencies(
        m.fixed_leg, USDCurrency(), m.floating_leg, EURCurrency()
    )
    return swap, {"index": m.euribor}


def _cross_currency_many_legs(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ConstNotionalCrossCurrencySwap.from_multi_and_currencies(
        [m.fixed_leg, m.floating_leg], [True, False], [USDCurrency(), EURCurrency()]
    )
    return swap, {"index": m.euribor}


def _cross_currency_fixed_vs_floating(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ConstNotionalCrossCurrencyFixedVsFloatingSwap(
        SwapType.Payer, 100.0, USDCurrency(), _ANNUAL, 0.02, _THIRTY360, _FOLLOWING, 0, TARGET(), 90.0,
        EURCurrency(), _SEMIANNUAL, m.euribor, 0.001, _FOLLOWING, 0, TARGET(),
    )
    return swap, {"index": m.euribor}


def _cross_currency_basis(m: _Market) -> tuple[Swap, _Subjects]:
    swap = ConstNotionalCrossCurrencyBasisSwap(
        100.0, USDCurrency(), _QUARTERLY, m.sofr, 0.0, 1.0, 90.0, EURCurrency(), _SEMIANNUAL, m.euribor, 0.001, 1.0
    )
    return swap, {"index": m.sofr, "other index": m.euribor}


_SWAPS: dict[str, Callable[[_Market], tuple[Swap, _Subjects]]] = {
    "Swap of two legs": _swap_of_two_legs,
    "Swap of many legs": _swap_of_many_legs,
    "VanillaSwap": lambda m: (m.vanilla, {"index": m.euribor}),
    "OvernightIndexedSwap": _overnight_indexed_swap,
    "MultipleResetsSwap": _multiple_resets_swap,
    "ZeroCouponSwap, payment": _zero_coupon_swap_payment,
    "ZeroCouponSwap, rate": _zero_coupon_swap_rate,
    "BMASwap": _bma_swap,
    "FloatFloatSwap": _float_float_swap,
    "NonstandardSwap": lambda m: (NonstandardSwap.from_swap(m.vanilla), {"index": m.euribor}),
    "IrregularSwap": lambda m: (m.irregular(), {"index": m.euribor}),
    "AssetSwap": _asset_swap,
    "CPISwap": _cpi_swap,
    "YearOnYearInflationSwap": _year_on_year_inflation_swap,
    "ZeroCouponInflationSwap": _zero_coupon_inflation_swap,
    "EquityTotalReturnSwap": _equity_total_return_swap,
    "ConstNotionalCrossCurrencySwap of two legs": _cross_currency_two_legs,
    "ConstNotionalCrossCurrencySwap of many legs": _cross_currency_many_legs,
    "ConstNotionalCrossCurrencyFixedVsFloatingSwap": _cross_currency_fixed_vs_floating,
    "ConstNotionalCrossCurrencyBasisSwap": _cross_currency_basis,
}


def _yoy_inflation_cap(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    leg = (
        YoYInflationLeg(_ANNUAL, UnitedKingdom(), m.yoy, _LAG, InterpolationType.Flat)
        .with_notionals(100.0)
        .with_payment_day_counter(_ACT365)
        .build()
    )
    return YoYInflationCap(leg, [0.03]), {"index": m.yoy}, {"leg 0": leg}


def _floating_rate_bond(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    bond = FloatingRateBond(2, 100.0, _SEMIANNUAL, m.euribor, _ACT360)
    return bond, {"index": m.euribor}, {"leg 0": bond.cashflows()}


def _zero_coupon_bond(_: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    bond = ZeroCouponBond(2, TARGET(), 100.0, _END)
    return bond, {}, {"leg 0": bond.cashflows()}


def _bond_forward(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    _always(m.bond)
    forward = BondForward(
        _START, _START + _months(6), PositionType.Long, 100.0, 2, _ACT365, TARGET(), _FOLLOWING, m.bond, m.curve,
        m.curve,
    )
    return forward, {"bond": m.bond, "curve": m.curve}, {}


def _swaption(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    _always(m.vanilla)
    return (
        Swaption(m.vanilla, EuropeanExercise(_START)),
        {"swap": m.vanilla, "index": m.euribor},
        _legs(m.vanilla),
    )


def _irregular_swaption(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    swap = m.irregular()
    return IrregularSwaption(swap, EuropeanExercise(_START)), {"swap": swap, "index": m.euribor}, {}


def _credit_default_swap() -> tuple[CreditDefaultSwap, FaceValueClaim]:
    claim = FaceValueClaim()
    swap = CreditDefaultSwap(
        ProtectionSide.Buyer, 100.0, 0.01, _QUARTERLY, _FOLLOWING, _ACT360, True, True, claim=claim
    )
    return swap, claim


def _cds(_: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    swap, claim = _credit_default_swap()
    return swap, {"claim": claim}, {"leg 0": swap.coupons()}


def _cds_option(_: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    swap, _claim = _credit_default_swap()
    _always(swap)
    return CdsOption(swap, EuropeanExercise(_START)), {"swap": swap}, {"leg 0": swap.coupons()}


def _forward_rate_agreement(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    fra = ForwardRateAgreement(m.euribor, _START, PositionType.Long, 0.03, 100.0, discount_curve=m.curve)
    return fra, {"index": m.euribor, "curve": m.curve}, {}


def _overnight_index_future(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    adjustment = SimpleQuote(0.0)
    return (
        OvernightIndexFuture(m.sofr, _START, _END, adjustment),
        {"index": m.sofr, "quote": adjustment},
        {},
    )


def _stock(_: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    price = SimpleQuote(10.0)
    return Stock(price), {"quote": price}, {}


def _composite(m: _Market) -> tuple[Instrument, _Subjects, _Flows]:
    composite = CompositeInstrument()
    composite.add(m.bond)
    return composite, {"bond": m.bond}, {"leg 0": m.bond.cashflows()}


_OTHERS: dict[str, Callable[[_Market], tuple[Instrument, _Subjects, _Flows]]] = {
    "YoYInflationCap": _yoy_inflation_cap,
    "FixedRateBond": lambda m: (m.bond, {}, {"leg 0": m.bond.cashflows()}),
    "FloatingRateBond": _floating_rate_bond,
    "ZeroCouponBond": _zero_coupon_bond,
    "BondForward": _bond_forward,
    "CapFloor": lambda m: (Cap(m.floating_leg, [0.03]), {"index": m.euribor}, {"leg 0": m.floating_leg}),
    "Swaption": _swaption,
    "IrregularSwaption": _irregular_swaption,
    "CreditDefaultSwap": _cds,
    "CdsOption": _cds_option,
    "ForwardRateAgreement": _forward_rate_agreement,
    "OvernightIndexFuture": _overnight_index_future,
    "Stock": _stock,
    "CompositeInstrument": _composite,
}


@pytest.mark.parametrize("name", [n.removeprefix("listens/") for n in _CASES if n.startswith("listens/")])
def test_what_an_instrument_listens_to(name: str) -> None:
    market = _Market()
    if name in _SWAPS:
        swap, subjects = _SWAPS[name](market)
        instrument: Instrument = swap
        flows = _legs(swap)
    else:
        instrument, subjects, flows = _OTHERS[name](market)

    listener = _Listener()
    instrument.always_forward_notifications()
    instrument.register_with(listener)

    def heard(change: Callable[[], None]) -> int:
        listener.heard = 0
        change()
        return listener.heard

    def tomorrow() -> None:
        ObservableSettings().evaluation_date = _TODAY + 1

    actual: dict[str, object] = {"evaluation date": heard(tomorrow)}
    ObservableSettings().evaluation_date = _TODAY
    actual |= {what: heard(subject.notify_observers) for what, subject in subjects.items()}
    actual |= {what: [heard(flow.notify_observers) for flow in leg] for what, leg in flows.items()}
    assert actual == _CASES[f"listens/{name}"]
