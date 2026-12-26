"""Pricing engines refuse the same things as C++, with the same words.

Reference: ``migration-harness/cpp/probes/java/pricingengines/engine_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_leg import ibor_leg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import JPYCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.cap_floor import CapFloor, CapFloorType
from pquantlib.instruments.const_notional_cross_currency_swap import (
    ConstNotionalCrossCurrencySwap,
    ConstNotionalCrossCurrencySwapArguments,
    ConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.instruments.credit_default_swap import (
    CreditDefaultSwap,
    CreditDefaultSwapArguments,
    CreditDefaultSwapResults,
    ProtectionSide,
)
from pquantlib.instruments.double_barrier_option import (
    DoubleBarrierOption,
    DoubleBarrierOptionArguments,
    DoubleBarrierType,
)
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.fx_forward import FxForward, FxForwardArguments
from pquantlib.instruments.instrument import InstrumentResults
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.perpetual_futures import PerpetualFutures, PerpetualFuturesPayoffType
from pquantlib.instruments.simple_chooser_option import SimpleChooserOption
from pquantlib.instruments.swap import SwapArguments, SwapResults
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.american_payoff_at_expiry import AmericanPayoffAtExpiry
from pquantlib.pricingengines.american_payoff_at_hit import AmericanPayoffAtHit
from pquantlib.pricingengines.asian.analytic_continuous_geometric_average_price_engine import (
    AnalyticContinuousGeometricAveragePriceAsianEngine,
)
from pquantlib.pricingengines.barrier.analytic_double_barrier_engine import (
    AnalyticDoubleBarrierEngine,
)
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BachelierCapFloorEngine,
    BlackCapFloorEngine,
)
from pquantlib.pricingengines.credit.integral_cds_engine import IntegralCdsEngine
from pquantlib.pricingengines.credit.isda_cds_engine import IsdaCdsEngine
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.pricingengines.exotic.analytic_simple_chooser_engine import (
    AnalyticSimpleChooserEngine,
)
from pquantlib.pricingengines.forward.discounting_fx_forward_engine import (
    DiscountingFxForwardEngine,
)
from pquantlib.pricingengines.futures.discounting_perpetual_futures_engine import (
    DiscountingPerpetualFuturesEngine,
)
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.swap.cva_swap_engine import CounterpartyAdjSwapEngine
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
)
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/engine/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()
_EUR, _USD = EURCurrency(), USDCurrency()
_FOLLOWING = BusinessDayConvention.Following


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _check(name: str, f: Callable[[], object]) -> None:
    expected = _CASES[name]
    if expected == "no error":
        f()
    elif isinstance(expected, str):
        with pytest.raises(LibraryException) as refusal:
            f()
        assert str(refusal.value) == expected
    else:
        tight(cast("float", f()), expected)


def _flat(date: Date, rate: float, dc: DayCounter = _DC) -> FlatForward:
    return FlatForward.from_rate(date, rate, dc)


def _curve() -> FlatForward:
    return _flat(_TODAY, 0.03)


def _other() -> FlatForward:
    return _flat(_TODAY, 0.01)


def _late() -> FlatForward:
    return _flat(_TODAY + 10, 0.01)


def _spot() -> SimpleQuote:
    return SimpleQuote(1.2)


def _hazard() -> FlatHazardRate:
    return FlatHazardRate.from_rate(_TODAY, 0.02, _DC)


def _schedule(start: Date, years: int, step: Period) -> Schedule:
    return Schedule.from_rule(
        start,
        start + Period(years, TimeUnit.Years),
        step,
        TARGET(),
        _FOLLOWING,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Forward,
        False,
    )


# --- foreign exchange forward ----------------------------------------------------


def _fx(source: FlatForward | None, target: FlatForward | None, spot: Quote | None) -> float:
    forward = FxForward(1.0e6, _EUR, 1.1e6, _USD, _TODAY + 365, True)
    forward.set_pricing_engine(DiscountingFxForwardEngine(source, target, spot))
    return forward.npv()


@pytest.mark.parametrize(
    ("name", "f"),
    [
        ("all", lambda: _fx(_curve(), _other(), _spot())),
        ("nothing", lambda: _fx(None, None, None)),
        ("no target curve", lambda: _fx(_curve(), None, None)),
        ("no spot", lambda: _fx(_curve(), _other(), None)),
        ("late source curve", lambda: _fx(_late(), _late(), _spot())),
        ("late target curve", lambda: _fx(_curve(), _late(), _spot())),
        ("spot of zero", lambda: _fx(_curve(), _other(), SimpleQuote(0.0))),
        (
            "rate and currencies",
            lambda: FxForward.from_forward_rate(1.0e6, _EUR, _EUR, -1.0, _TODAY + 365, True),
        ),
        (
            "rate and nominal",
            lambda: FxForward.from_forward_rate(-1.0e6, _EUR, _USD, -1.0, _TODAY + 365, True),
        ),
        ("rate", lambda: FxForward.from_forward_rate(1.0e6, _EUR, _USD, -1.0, _TODAY + 365, True)),
    ],
)
def test_fx_forward(name: str, f: Callable[[], object]) -> None:
    _check(f"fx forward: {name}", f)


def test_fx_forward_arguments() -> None:
    a = FxForwardArguments()
    a.settlement_date = a.maturity_date = _TODAY
    a.source_nominal = 1.0
    _check("fx forward: no target nominal", a.validate)
    a.target_nominal = 1.0
    a.source_currency = _EUR
    _check("fx forward: no target currency", a.validate)
    a.target_currency = _USD
    a.settlement_date = Date()
    _check("fx forward: no settlement date", a.validate)


def test_fx_forward_settles_from_the_evaluation_date() -> None:
    forward = FxForward(1.0e6, _EUR, 1.1e6, _USD, _TODAY + 365, True)
    assert forward.settlement_date() == _TODAY + 2


# --- perpetual futures -----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "domestic", "foreign"),
    [("nothing", None, None), ("no foreign curve", _curve, None), ("no spot", _curve, _other)],
)
def test_perpetual_futures(
    name: str,
    domestic: Callable[[], FlatForward] | None,
    foreign: Callable[[], FlatForward] | None,
) -> None:
    futures = PerpetualFutures(PerpetualFuturesPayoffType.Linear)
    futures.set_pricing_engine(
        DiscountingPerpetualFuturesEngine(
            domestic() if domestic else None,
            foreign() if foreign else None,
            None,
            [0.0],
            [0.0001],
            [0.0],
            max_t=1.0,
        )
    )
    _check(f"perpetual futures: {name}", futures.npv)


# --- credit default swaps --------------------------------------------------------


def _cds(engine: PricingEngine) -> CreditDefaultSwap:
    cds = CreditDefaultSwap(
        ProtectionSide.Buyer,
        1.0e6,
        0.01,
        _schedule(_TODAY, 5, Period(3, TimeUnit.Months)),
        _FOLLOWING,
        Actual360(),
    )
    cds.set_pricing_engine(engine)
    return cds


_DAY = Period(1, TimeUnit.Days)


@pytest.mark.parametrize(
    ("name", "engine"),
    [
        ("mid-point: nothing", lambda: MidPointCdsEngine(None, 0.4, None)),
        ("mid-point: no probability", lambda: MidPointCdsEngine(None, 0.4, _curve())),
        ("integral: null period", lambda: IntegralCdsEngine(Period(), None, 0.4, None)),
        ("integral: nothing", lambda: IntegralCdsEngine(_DAY, None, 0.4, None)),
        ("integral: no probability", lambda: IntegralCdsEngine(_DAY, None, 0.4, _curve())),
        ("ISDA: nothing", lambda: IsdaCdsEngine(None, 0.4, None)),
        ("ISDA: no probability", lambda: IsdaCdsEngine(None, 0.4, _curve())),
        ("ISDA: all", lambda: IsdaCdsEngine(_hazard(), 0.4, _curve())),
    ],
)
def test_credit_default_swap_engines(name: str, engine: Callable[[], PricingEngine]) -> None:
    _check(name, lambda: _cds(engine()).npv())


class _CdsWithoutResults(GenericEngine[CreditDefaultSwapArguments, InstrumentResults]):
    def __init__(self) -> None:
        super().__init__(CreditDefaultSwapArguments(), InstrumentResults())

    def calculate(self) -> None: ...


class _IdleCds(GenericEngine[CreditDefaultSwapArguments, CreditDefaultSwapResults]):
    def __init__(self) -> None:
        super().__init__(CreditDefaultSwapArguments(), CreditDefaultSwapResults())

    def calculate(self) -> None:
        self._results.value = 0.0


def test_credit_default_swap() -> None:
    cds = _cds(_CdsWithoutResults())
    _check("cds: other results", cds.npv)
    _check("cds: other arguments", lambda: cds.setup_arguments(SwapArguments()))
    cds.set_pricing_engine(_IdleCds())
    _check("cds: accrual rebate", cds.accrual_rebate_npv)
    _check("cds: fair upfront", cds.fair_upfront)


# --- bond and caps ---------------------------------------------------------------


def test_bond() -> None:
    schedule = _schedule(_TODAY, 5, Period(1, TimeUnit.Years))
    bond = FixedRateBond(0, 100.0, schedule, [0.03], _DC)
    bond.set_pricing_engine(DiscountingBondEngine(None))
    _check("bond: no curve", bond.npv)
    bond.set_pricing_engine(DiscountingBondEngine(_curve()))
    _check("bond: error estimate", bond.error_estimate)


def _surface(kind: VolatilityType, shift: float) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        business_day_convention=_FOLLOWING,
        volatility=0.2,
        calendar=NullCalendar(),
        day_counter=_DC,
        settlement_days=0,
        volatility_type=kind,
        displacement=shift,
    )


def _cap(engine: PricingEngine) -> float:
    index = Euribor(Period(6, TimeUnit.Months), _curve())
    leg = ibor_leg(_schedule(_TODAY + 10, 3, Period(6, TimeUnit.Months)), index, [100.0])
    cap = CapFloor(CapFloorType.Cap, leg, [0.03])
    cap.set_pricing_engine(engine)
    return cap.npv()


@pytest.mark.parametrize(
    ("name", "f"),
    [
        (
            "Black cap: normal volatility",
            lambda: BlackCapFloorEngine(_curve(), _surface(VolatilityType.Normal, 0.0)),
        ),
        (
            "Bachelier cap: lognormal volatility",
            lambda: BachelierCapFloorEngine(
                _curve(), _surface(VolatilityType.ShiftedLognormal, 0.0)
            ),
        ),
        (
            "Black cap: other displacement",
            lambda: BlackCapFloorEngine(
                _curve(), _surface(VolatilityType.ShiftedLognormal, 0.01), displacement=0.02
            ),
        ),
        ("Black cap: no curve", lambda: _cap(BlackCapFloorEngine(None, 0.2))),
        ("Bachelier cap: no curve", lambda: _cap(BachelierCapFloorEngine(None, 0.2))),
    ],
)
def test_cap_engines(name: str, f: Callable[[], object]) -> None:
    _check(name, f)


# --- swap with counterparty risk -------------------------------------------------


def _swap() -> FixedVsFloatingSwap:
    index = Euribor(Period(6, TimeUnit.Months), _curve())
    return MakeVanillaSwap(Period(5, TimeUnit.Years), index, 0.03).with_nominal(100.0).build()


@pytest.mark.parametrize(
    ("name", "engine"),
    [
        (
            "nothing but the investor",
            lambda: CounterpartyAdjSwapEngine(None, None, None, 0.4, _hazard()),
        ),
        (
            "no probability",
            lambda: CounterpartyAdjSwapEngine(_curve(), None, None, 0.4, _hazard()),
        ),
        ("no probability at all", lambda: CounterpartyAdjSwapEngine(_curve(), None, None, 0.4)),
        ("no engine", lambda: CounterpartyAdjSwapEngine(_curve(), None, _hazard(), 0.4)),
        (
            "volatility without a curve",
            lambda: CounterpartyAdjSwapEngine(None, 0.2, _hazard(), 0.4),
        ),
        ("all", lambda: CounterpartyAdjSwapEngine(_curve(), 0.2, _hazard(), 0.4)),
    ],
)
def test_counterparty_risk(name: str, engine: Callable[[], PricingEngine]) -> None:
    def value() -> float:
        swap = _swap()
        swap.set_pricing_engine(engine())
        return swap.npv()

    _check(f"cva: {name}", value)


def test_counterparty_risk_needs_an_ibor_leg() -> None:
    engine = CounterpartyAdjSwapEngine(_curve(), 0.2, _hazard(), 0.4)
    arguments = engine.get_arguments()
    _swap().setup_arguments(arguments)
    # paid in the past, so nobody asks for its rate
    index: Any = EuriborSwapIsdaFixA(Period(5, TimeUnit.Years), _curve())
    coupon = FloatingRateCoupon(_TODAY - 10, 100.0, _TODAY - 375, _TODAY - 10, 2, index)
    arguments.legs[1].insert(0, coupon)
    _check("cva: floating leg of swap rates", engine.calculate)


# --- swap in two currencies ------------------------------------------------------

_PAY = [(100.0, _TODAY), (100.0, _TODAY + 365)]
_RECEIVE = [(120.0, _TODAY), (110.0, _TODAY + 365)]


def _two_currencies(second: Currency = _USD) -> ConstNotionalCrossCurrencySwap:
    pay, receive = ([SimpleCashFlow(*flow) for flow in leg] for leg in (_PAY, _RECEIVE))
    return ConstNotionalCrossCurrencySwap.from_legs_and_currencies(pay, _EUR, receive, second)


def _two_currency_value(
    domestic: FlatForward | None,
    foreign: FlatForward | None,
    spot: Quote | None,
    include: bool | None = None,
    second: Currency = _USD,
    **dates: Date,
) -> float:
    swap = _two_currencies(second)
    swap.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(
            _EUR, domestic, _USD, foreign, spot, include, **dates
        )
    )
    return swap.npv()


@pytest.mark.parametrize(
    ("name", "f"),
    [
        ("nothing", lambda: _two_currency_value(None, None, None)),
        ("no foreign curve", lambda: _two_currency_value(_curve(), None, None)),
        ("no spot", lambda: _two_currency_value(_curve(), _other(), None)),
        ("other reference date", lambda: _two_currency_value(_curve(), _late(), _spot())),
        (
            "early settlement",
            lambda: _two_currency_value(_curve(), _other(), _spot(), settlement_date=_TODAY - 1),
        ),
        (
            "early npv date",
            lambda: _two_currency_value(_curve(), _other(), _spot(), npv_date=_TODAY - 1),
        ),
        (
            "early fx date",
            lambda: _two_currency_value(
                _curve(), _other(), _spot(), spot_fx_settle_date=_TODAY - 1
            ),
        ),
        (
            "without flows of today",
            lambda: _two_currency_value(_curve(), _other(), _spot(), False),
        ),
        ("with flows of today", lambda: _two_currency_value(_curve(), _other(), _spot(), True)),
        (
            "as the settings say, without",
            lambda: _two_currency_value(_curve(), _other(), _spot()),
        ),
        (
            "third currency",
            lambda: _two_currency_value(_curve(), _other(), _spot(), second=JPYCurrency()),
        ),
        (
            "sizes of currencies",
            lambda: ConstNotionalCrossCurrencySwap.from_multi_and_currencies(
                [[], []], [True, False], [_EUR]
            ),
        ),
        (
            "sizes of legs and currencies",
            lambda: ConstNotionalCrossCurrencySwap.from_multi_and_currencies(
                [[], []], [True], [_EUR, _USD]
            ),
        ),
        ("other arguments", lambda: _two_currencies().setup_arguments(SwapArguments())),
    ],
)
def test_two_currencies(name: str, f: Callable[[], object]) -> None:
    _check(f"two currencies: {name}", f)


def test_two_currencies_with_the_flows_of_the_settings() -> None:
    settings = ObservableSettings()
    settings.include_reference_date_events = True
    try:
        _check(
            "two currencies: as the settings say, with",
            lambda: _two_currency_value(_curve(), _other(), _spot()),
        )
    finally:
        settings.include_reference_date_events = False


class _PlainResults(GenericEngine[ConstNotionalCrossCurrencySwapArguments, SwapResults]):
    def __init__(self) -> None:
        super().__init__(ConstNotionalCrossCurrencySwapArguments(), SwapResults())

    def calculate(self) -> None:
        self._results.value = 0.0


class _Sizes(ConstNotionalCrossCurrencySwapEngine):
    def __init__(self, field: str) -> None:
        super().__init__()
        self._field: str = field

    def calculate(self) -> None:
        self._results.value = 0.0
        setattr(self._results, self._field, [0.0, 0.0, 0.0])


def test_results_of_two_currencies() -> None:
    swap = _two_currencies()
    swap.set_pricing_engine(_PlainResults())
    _check("two currencies: other results", swap.npv)
    for n, field in enumerate(("in_ccy_leg_npv", "in_ccy_leg_bps", "npv_date_discounts")):
        swap.set_pricing_engine(_Sizes(field))
        _check(f"two currencies: wrong number {n}", swap.npv)


def test_arguments_of_two_currencies() -> None:
    a = ConstNotionalCrossCurrencySwapArguments()
    a.legs = [[]]
    a.payer = [1.0]
    _check("two currencies: arguments", a.validate)


# --- options ---------------------------------------------------------------------


def _process(rate_day_counter: DayCounter = _DC) -> GeneralizedBlackScholesProcess:
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=_flat(_TODAY, 0.02),
        risk_free_ts=_flat(_TODAY, 0.05, rate_day_counter),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), volatility=0.25, day_counter=_DC
        ),
    )


def _european() -> EuropeanExercise:
    return EuropeanExercise(_TODAY + 365)


def test_seasoned_geometric_asian_option() -> None:
    option = ContinuousAveragingAsianOption(
        AverageType.Geometric,
        PlainVanillaPayoff(OptionType.Call, 100.0),
        _european(),
        _TODAY - 100,
    )
    option.set_pricing_engine(AnalyticContinuousGeometricAveragePriceAsianEngine(_process()))
    _check("Asian: seasoned", option.npv)


@pytest.mark.parametrize("kind", [DoubleBarrierType.KIKO, DoubleBarrierType.KOKI])
@pytest.mark.parametrize("side", list(OptionType))
def test_double_barrier(kind: DoubleBarrierType, side: OptionType) -> None:
    option = DoubleBarrierOption(
        kind, 80.0, 120.0, 0.0, PlainVanillaPayoff(side, 100.0), _european()
    )
    option.set_pricing_engine(AnalyticDoubleBarrierEngine(_process()))
    _check(f"double barrier: {kind.name} {side.name.lower()}", option.npv)


@pytest.mark.parametrize("side", list(OptionType))
def test_double_barrier_arguments_without_a_type(side: OptionType) -> None:
    """The option never lets such arguments through: only who fills them by hand reaches the engine."""
    engine = AnalyticDoubleBarrierEngine(_process())
    arguments = engine.get_arguments()
    assert isinstance(arguments, DoubleBarrierOptionArguments)
    arguments.payoff = PlainVanillaPayoff(side, 100.0)
    arguments.exercise = _european()
    arguments.barrier_lo, arguments.barrier_hi = 80.0, 120.0
    _check(f"double barrier: no type {side.name.lower()}", engine.calculate)


def _american_digital(
    paid: str, discount: float, dividend_discount: float, side: OptionType = OptionType.Call
) -> AmericanPayoffAtHit | AmericanPayoffAtExpiry:
    payoff = CashOrNothingPayoff(side, 110.0, 10.0)
    if paid == "hit":
        return AmericanPayoffAtHit(100.0, discount, dividend_discount, 0.04, payoff)
    return AmericanPayoffAtExpiry(100.0, discount, dividend_discount, 0.04, payoff, True)


@pytest.mark.parametrize("paid", ["hit", "expiry"])
def test_american_digital(paid: str) -> None:
    """A discount of zero is refused before the constructor could say 'null discount not handled yet'."""
    _check(f"at {paid}: no discount", lambda: _american_digital(paid, 0.0, 0.9))
    _check(f"at {paid}: no discounts", lambda: _american_digital(paid, 0.0, 0.0))
    _check(f"at {paid}: no dividend discount", lambda: _american_digital(paid, 0.9, 0.0))
    _check(f"at {paid}: no type", lambda: _american_digital(paid, 0.9, 0.95, cast(Any, 0)))


def test_chooser() -> None:
    option = SimpleChooserOption(_TODAY + 100, 100.0, _european())
    option.set_pricing_engine(AnalyticSimpleChooserEngine(_process(Actual360())))
    _check("chooser: day counters", option.npv)


@pytest.mark.parametrize(
    ("name", "formula"),
    [
        ("no engine", ComplexLogFormula.OptimalCV),
        ("gaussian without an engine", ComplexLogFormula.Gatheral),
    ],
)
def test_heston_control_variate(name: str, formula: ComplexLogFormula) -> None:
    _check(
        f"Heston: {name}", lambda: AnalyticHestonEngine.AP_Helper(1.0, 100.0, 100.0, formula, None)
    )
