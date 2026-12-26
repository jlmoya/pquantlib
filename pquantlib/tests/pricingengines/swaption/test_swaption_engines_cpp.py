"""The Black and Bachelier swaption engines, and the other engines with swaptions on overnight-indexed swaps.

References: ``migration-harness/cpp/probes/java/pricingengines/swaption/{black_style,overnight}_swaptions_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise, EuropeanExercise, Exercise
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap, FixedVsFloatingSwapArguments
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption, SwaptionPriceType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.methods.lattices.discretized_swap import DiscretizedSwap
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observer
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import (
    BachelierSwaptionEngine,
    BlackSwaptionEngine,
    CashAnnuityModel,
)
from pquantlib.pricingengines.swaption.g2_swaption_engine import G2SwaptionEngine
from pquantlib.pricingengines.swaption.gaussian1d_jamshidian_swaption_engine import (
    Gaussian1dJamshidianSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_ROOT: Final = "java/pricingengines/swaption/"
_BLACK: Final[list[dict[str, Any]]] = load(_ROOT + "black/style/swaptions")["cases"]
_BLACK_CASES: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in _BLACK}
_OVERNIGHT: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load(_ROOT + "overnight/swaptions")["cases"]}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DC: Final = Actual365Fixed()
_THIRTY360: Final = Thirty360(Convention.BondBasis)
_CALENDAR: Final = TARGET()
_EXPIRY: Final = _CALENDAR.advance(_TODAY, 1, TimeUnit.Years)
_START: Final = _CALENDAR.advance(_EXPIRY, 2, TimeUnit.Days)
_EUROPEAN: Final = EuropeanExercise(_EXPIRY)
_PAYER: Final = SwapType.Payer
_NORMAL: Final = VolatilityType.Normal
_LOGNORMAL: Final = VolatilityType.ShiftedLognormal
_SWAP_RATE: Final = CashAnnuityModel.SwapRate
_SETTLEMENTS: Final[list[tuple[SettlementType, SettlementMethod]]] = [
    (SettlementType.Physical, SettlementMethod.PhysicalOTC),
    (SettlementType.Physical, SettlementMethod.PhysicalCleared),
    (SettlementType.Cash, SettlementMethod.CollateralizedCashPrice),
    (SettlementType.Cash, SettlementMethod.ParYieldCurve),
]


def _schedule(months: int) -> Schedule:
    end = _CALENDAR.advance(_START, 5, TimeUnit.Years)
    following = BusinessDayConvention.ModifiedFollowing
    tenor = Period(months, TimeUnit.Months)
    return Schedule.from_rule(_START, end, tenor, _CALENDAR, following, following, DateGeneration.Forward, False)


class _Market:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.rate = SimpleQuote(0.03)
        forward = FlatForward(reference_date=_TODAY, forward=self.rate, day_counter=_DC)
        self.discount = FlatForward.from_rate(_TODAY + 2, 0.02, _DC)
        self.euribor, self.eonia = Euribor6M(forward), Eonia(forward)
        self.annual, self.semiannual = _schedule(12), _schedule(6)

    def swap(self, overnight: bool, swap_type: SwapType = _PAYER, spread: float = 0.0) -> FixedVsFloatingSwap:
        if overnight:
            return OvernightIndexedSwap(swap_type, 1.0e6, self.annual, 0.031, _THIRTY360, self.eonia, spread)
        return VanillaSwap(
            swap_type, 1.0e6, self.annual, 0.031, _THIRTY360, self.semiannual, self.euribor, spread,
            self.euribor.day_counter(),
        )

    def surface(self, kind: VolatilityType) -> SwaptionVolatilityMatrix:
        unit = 0.01 if kind == _NORMAL else 0.3
        return SwaptionVolatilityMatrix(
            calendar=_CALENDAR, business_day_convention=BusinessDayConvention.Following,
            option_tenors=[Period(6, TimeUnit.Months), Period(2, TimeUnit.Years)],
            swap_tenors=[Period(2, TimeUnit.Years), Period(7, TimeUnit.Years)],
            volatilities=np.array([[unit, 0.9 * unit], [0.8 * unit, 0.7 * unit]]), day_counter=_DC,
            volatility_type=kind, settlement_days=0,
            shifts=None if kind == _NORMAL else np.array([[0.01, 0.02], [0.015, 0.025]]),
        )

    def engine(self, name: str) -> PricingEngine:
        curve = self.discount
        match name:
            case "black":
                return BlackSwaptionEngine(curve, 0.25)
            case "black shifted":
                return BlackSwaptionEngine(curve, SimpleQuote(0.25), _DC, 0.01, _SWAP_RATE)
            case "black surface":
                return BlackSwaptionEngine(curve, self.surface(_LOGNORMAL), model=_SWAP_RATE)
            case "bachelier":
                return BachelierSwaptionEngine(curve, 0.008)
            case "bachelier swap rate":
                return BachelierSwaptionEngine(curve, SimpleQuote(0.008), _DC, _SWAP_RATE)
            case _:
                return BachelierSwaptionEngine(curve, self.surface(_NORMAL), model=_SWAP_RATE)


@pytest.mark.parametrize("case", [c for c in _BLACK if c["name"].startswith("price/")], ids=lambda c: c["name"])
def test_prices(case: dict[str, Any]) -> None:
    market = _Market()
    settlement: int = case["inputs"]["settlement"]
    swap = market.swap(
        case["inputs"]["overnight"], SwapType.Receiver if settlement % 2 else _PAYER, case["inputs"]["spread"]
    )
    swaption = Swaption(swap, _EUROPEAN, *_SETTLEMENTS[settlement])
    swaption.set_pricing_engine(market.engine(case["name"].split("/")[1]))
    seen = {
        "NPV": swaption.npv(), "valuationDate": swaption.valuation_date().serial_number(),
        "additional": swaption.additional_results(),
    }
    check(seen, case["expected"], case["name"])
    assert set(swaption.additional_results()) == set(case["expected"]["additional"])


@pytest.mark.parametrize("case", [c for c in _BLACK if c["name"].startswith("irregular/")], ids=lambda c: c["name"])
def test_the_cash_annuity_compounds_the_par_yield_from_coupon_to_coupon(case: dict[str, Any]) -> None:
    market, inputs = _Market(), case["inputs"]
    following = BusinessDayConvention.ModifiedFollowing
    fixed = Schedule.from_rule(
        _START, _CALENDAR.advance(_START, 58, TimeUnit.Months), Period(6, TimeUnit.Months), _CALENDAR, following,
        following, DateGeneration.Backward if inputs["rule"] == "front" else DateGeneration.Forward, False,
    )
    day_counter = ActualActual(ActualActualConvention[inputs["dayCounter"]])
    swap = VanillaSwap(
        _PAYER, 1.0e6, fixed, 0.031, day_counter, fixed, market.euribor, 0.0, market.euribor.day_counter()
    )
    swaption = Swaption(swap, _EUROPEAN, SettlementType.Cash, SettlementMethod.ParYieldCurve)
    swaption.set_pricing_engine(
        BlackSwaptionEngine(market.discount, 0.25, _DC, 0.0, CashAnnuityModel(inputs["model"]))
    )
    seen = {
        "NPV": swaption.npv(), "valuationDate": swaption.valuation_date().serial_number(),
        "additional": swaption.additional_results(),
    }
    check(seen, case["expected"], case["name"])


def test_errors() -> None:
    market = _Market()

    def price(
        engine: str | PricingEngine, exercise: Exercise = _EUROPEAN, swap: FixedVsFloatingSwap | None = None,
        *settlement: Any,
    ) -> float:
        swaption = Swaption(market.swap(False) if swap is None else swap, exercise, *settlement)
        swaption.set_pricing_engine(market.engine(engine) if isinstance(engine, str) else engine)
        return swaption.npv()

    def beyond_the_surface() -> float:
        later = _CALENDAR.advance(_TODAY, 3, TimeUnit.Years)
        start = _CALENDAR.advance(later, 2, TimeUnit.Days)
        following = BusinessDayConvention.Following
        schedule = Schedule.from_rule(
            start, start + Period(5, TimeUnit.Years), Period(6, TimeUnit.Months), _CALENDAR, following, following,
            DateGeneration.Forward, False,
        )
        swap = VanillaSwap(
            _PAYER, 1.0e6, schedule, 0.03, _THIRTY360, schedule, market.euribor, 0.0, market.euribor.day_counter()
        )
        return price(BlackSwaptionEngine(market.discount, market.surface(_LOGNORMAL)), EuropeanExercise(later), swap)

    cases: dict[str, Callable[[], object]] = {
        "exercise after start": lambda: price("black", EuropeanExercise(_START + 1)),
        "bermudan": lambda: price("black", BermudanExercise([_EXPIRY])),
        "beyond the surface": beyond_the_surface,
        "lognormal for bachelier": lambda: BachelierSwaptionEngine(market.discount, market.surface(_LOGNORMAL)),
        "normal for black": lambda: BlackSwaptionEngine(market.discount, market.surface(_NORMAL)),
        "cash without method": lambda: price("black", _EUROPEAN, None, SettlementType.Cash),
        "physical with par yield": lambda: price(
            "black", _EUROPEAN, None, SettlementType.Physical, SettlementMethod.ParYieldCurve
        ),
    }
    expected = {k.removeprefix("error/"): v for k, v in _BLACK_CASES.items() if k.startswith("error/")}
    assert {name: outcome(f) for name, f in cases.items()} == expected


@pytest.mark.parametrize("overnight", [False, True])
def test_implied_volatilities(overnight: bool) -> None:
    market = _Market()
    swaption = Swaption(market.swap(overnight), _EUROPEAN)
    root = f"implied/{int(overnight)}/"

    def implied(guess: float, *terms: Any) -> float:
        return swaption.implied_volatility(12000.0, market.discount, guess, 1.0e-12, 100, 1.0e-7, 4.0, *terms)

    check(implied(0.2), _BLACK_CASES[root + "lognormal"], "lognormal")
    check(implied(0.2, _LOGNORMAL, 0.02, SwaptionPriceType.Forward), _BLACK_CASES[root + "shifted"], "shifted")
    check(implied(0.01, _NORMAL), _BLACK_CASES[root + "normal"], "normal")
    check(implied(0.01, _NORMAL, 0.0, SwaptionPriceType.Forward), _BLACK_CASES[root + "normal forward"], "forward")


class _Counter(Observer):
    def __init__(self) -> None:
        self.count = 0

    def update(self) -> None:
        self.count += 1

    def next(self) -> int:
        result, self.count = self.count, 0
        return result


def test_the_annuity_model_of_a_bachelier_engine_is_the_shift_of_its_volatility() -> None:
    curve, quote = _Market().discount, SimpleQuote(0.008)
    engines = [
        BachelierSwaptionEngine(curve, 0.008), BachelierSwaptionEngine(curve, quote),
        BachelierSwaptionEngine(curve, 0.008, _DC, _SWAP_RATE), BachelierSwaptionEngine(curve, quote, _DC, _SWAP_RATE),
    ]
    assert [e.volatility().smile_section(1.0, 5.0).shift() for e in engines] == _BLACK_CASES["shifts"]


def test_an_engine_does_not_observe_the_volatility_of_a_number() -> None:
    curve = _Market().discount
    seen: list[int] = []
    for engine in (BlackSwaptionEngine(curve, 0.25), BlackSwaptionEngine(curve, SimpleQuote(0.25))):
        counter = _Counter()
        engine.register_with(counter)
        ObservableSettings().evaluation_date = _TODAY + 1
        seen.append(counter.next())
        ObservableSettings().evaluation_date = _TODAY
    assert seen == _BLACK_CASES["the evaluation date moves"]


def test_notifications() -> None:
    """The swap passes everything on, also when nobody asks for its value."""
    market = _Market()
    underlying = market.swap(False)
    swaption = Swaption(underlying, _EUROPEAN)
    volatility = SimpleQuote(0.25)
    swaption.set_pricing_engine(BlackSwaptionEngine(market.discount, volatility))
    counter = _Counter()
    swaption.register_with(counter)
    seen: list[float | bool] = [swaption.npv(), counter.next()]
    market.rate.set_value(0.031)
    seen += [counter.next() > 0, swaption.npv()]
    volatility.set_value(0.26)
    seen += [counter.next() > 0, swaption.npv()]
    ObservableSettings().evaluation_date = _EXPIRY + 1
    seen += [counter.next() > 0, swaption.npv()]
    underlying.set_pricing_engine(DiscountingSwapEngine(market.discount))
    seen.append(counter.next() > 0)
    ObservableSettings().evaluation_date = _TODAY
    seen.append(swaption.npv())
    check(seen, _BLACK_CASES["notifications"], "notifications")


class _OvernightMarket:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.curve = FlatForward.from_rate(_TODAY, 0.03, _DC)
        self.annual, self.semiannual = _schedule(12), _schedule(6)
        self.hull_white = HullWhite(self.curve, 0.05, 0.008)
        self.gsr = Gsr(self.curve, [], [0.008], 0.05)
        self.g2 = G2(self.curve, 0.05, 0.008, 0.1, 0.006, -0.5)

    def price(
        self, swap_type: SwapType, spread: float, nominals: list[float], exercise: Exercise, engine: PricingEngine
    ) -> float:
        swap = OvernightIndexedSwap(
            swap_type, nominals, self.annual, 0.031, _THIRTY360, Eonia(self.curve), spread, 2,
            overnight_nominals=nominals, overnight_schedule=self.semiannual,
        )
        swaption = Swaption(swap, exercise)
        swaption.set_pricing_engine(engine)
        return swaption.npv()


@pytest.mark.parametrize("swap_type", [_PAYER, SwapType.Receiver])
def test_overnight_swaptions(swap_type: SwapType) -> None:
    market = _OvernightMarket()
    # some days before the coupons, so that they are moved to the exercise dates
    annual = market.annual
    bermudan = BermudanExercise([_EXPIRY, annual.date(1) - 3, annual.date(2) - 2, annual.date(3) + 2])
    constant, same, amortizing = [1.0e6], [1.0e6] * 5, [1.0e6, 9.0e5, 8.0e5]
    tree = TreeSwaptionEngine(market.hull_white, 40)
    jamshidian = JamshidianSwaptionEngine(market.hull_white)
    gaussian = Gaussian1dJamshidianSwaptionEngine(market.gsr)
    integral = Gaussian1dSwaptionEngine(market.gsr, 32, 5.0)
    g2 = G2SwaptionEngine(market.g2, 6.0, 64)
    cases: dict[str, tuple[float, list[float], Exercise, PricingEngine]] = {
        "tree european": (0.002, constant, _EUROPEAN, tree),
        "tree bermudan": (0.002, constant, bermudan, tree),
        "tree with the same nominals": (0.0, same, bermudan, tree),
        "tree amortizing": (0.0, amortizing, bermudan, tree),
        "jamshidian": (0.0, constant, _EUROPEAN, jamshidian),
        "jamshidian with spread": (0.002, constant, _EUROPEAN, jamshidian),
        "jamshidian amortizing": (0.0, amortizing, _EUROPEAN, jamshidian),
        "gaussian jamshidian": (0.0, constant, _EUROPEAN, gaussian),
        "gaussian jamshidian with spread": (0.002, constant, _EUROPEAN, gaussian),
        "gaussian jamshidian amortizing": (0.0, amortizing, _EUROPEAN, gaussian),
        "gaussian integral": (0.002, constant, bermudan, integral),
        "gaussian integral with the same nominals": (0.0, same, bermudan, integral),
        "gaussian integral amortizing": (0.0, amortizing, bermudan, integral),
        "g2": (0.002, constant, _EUROPEAN, g2),
        "g2 amortizing": (0.0, amortizing, _EUROPEAN, g2),
    }
    side = "payer/" if swap_type == _PAYER else "receiver/"
    assert {n for n in _OVERNIGHT if n.startswith(side)} == {side + n for n in cases}
    for name, terms in cases.items():
        check(outcome(lambda: market.price(swap_type, *terms)), _OVERNIGHT[side + name], side + name)  # noqa: B023


def test_arguments_of_the_g2_engine() -> None:
    market = _OvernightMarket()
    cases = {
        "g2 without model": G2SwaptionEngine(None, 6.0, 64),
        "g2 with a negative range": G2SwaptionEngine(market.g2, -6.0, 64),
        "g2 without intervals": G2SwaptionEngine(market.g2, 6.0, 0),
    }
    for name, engine in cases.items():
        seen = outcome(lambda: market.price(_PAYER, 0.0, [1.0e6], _EUROPEAN, engine))  # noqa: B023
        check(seen, _OVERNIGHT[name], name)


def test_discretized_swap_without_nominal() -> None:
    market = _OvernightMarket()
    swap = VanillaSwap(
        _PAYER, 1.0e6, market.annual, 0.031, _THIRTY360, market.semiannual, Euribor6M(market.curve), 0.0, Actual360()
    )
    arguments = FixedVsFloatingSwapArguments()
    swap.setup_arguments(arguments)
    arguments.nominal = None

    def value() -> float:
        asset = DiscretizedSwap(arguments, _TODAY, _DC)
        times = asset.mandatory_times()
        asset.initialize(market.hull_white.tree(TimeGrid.with_mandatory_and_steps(times, 20)), times[-1])
        asset.rollback(0.0)
        return asset.present_value()

    check(outcome(value), _OVERNIGHT["discretized swap without nominal"])
