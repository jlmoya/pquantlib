"""Monte Carlo engines with either kind of random numbers, and what they give besides the value.

Reference: ``migration-harness/cpp/probes/java/pricingengines/mc_engine_policies_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from pquantlib.cashflows.ibor_leg import ibor_leg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.asian_option import (
    ContinuousAveragingAsianOption,
    DiscreteAveragingAsianOption,
)
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.basket_option import BasketOption, MaxBasketPayoff
from pquantlib.instruments.cap_floor import Cap
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.analytic_cont_geom_av_price_heston_engine import (
    AnalyticContinuousGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_discr_geom_av_price_heston_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.basket.mc_american_basket_engine import MakeMCAmericanBasketEngine
from pquantlib.pricingengines.basket.mc_european_basket_engine import MakeMCEuropeanBasketEngine
from pquantlib.pricingengines.capfloor.mc_hull_white_engine import MakeMCHullWhiteCapFloorEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.mc_american_engine import MakeMCAmericanEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/mc/engine/policies")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_EXPIRY = _TODAY + 365
_DC = Actual365Fixed()
_AMERICAN = AmericanExercise(_TODAY, _EXPIRY)
_EUROPEAN = EuropeanExercise(_EXPIRY)


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, _DC)


def _process(spot: float, q: float, r: float, volatility: float) -> GeneralizedBlackScholesProcess:
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(spot),
        dividend_ts=_flat(q),
        risk_free_ts=_flat(r),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=TARGET(), volatility=volatility, day_counter=_DC
        ),
    )


def _processes() -> StochasticProcessArray:
    return StochasticProcessArray(
        [_process(100.0, 0.02, 0.05, 0.25), _process(95.0, 0.01, 0.05, 0.30)],
        [[1.0, 0.4], [0.4, 1.0]],
    )


def _basket(exercise: AmericanExercise | EuropeanExercise) -> BasketOption:
    return BasketOption(MaxBasketPayoff(PlainVanillaPayoff(OptionType.Put, 105.0)), exercise)


def _cap() -> tuple[Cap, HullWhite]:
    curve = _flat(0.03)
    euribor = Euribor6M(curve)
    schedule = Schedule.from_rule(
        Date.from_ymd(18, Month.September, 2015),
        Date.from_ymd(18, Month.September, 2018),
        Period(6, TimeUnit.Months),
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Forward,
        False,
    )
    euribor.add_fixing(_TODAY, 0.03, force_overwrite=True)
    return Cap(ibor_leg(schedule, euribor, [100.0]), [0.03]), HullWhite(curve, 0.05, 0.01)


def _agrees(call: Callable[[], float], expected: float | dict[str, str]) -> None:
    if isinstance(expected, dict):
        with pytest.raises(LibraryException) as e:
            call()
        assert str(e.value) == expected["error"]
    else:
        tight(call(), expected)


def _check(name: str, instrument: Instrument, engine: Callable[[], PricingEngine]) -> None:
    expected = _CASES[name]

    def value() -> float:
        instrument.set_pricing_engine(engine())
        return instrument.npv()

    _agrees(value, expected["value"])
    if not isinstance(expected["value"], dict):
        _agrees(instrument.error_estimate, expected["error estimate"])
        _agrees(lambda: instrument.result("exerciseProbability"), expected["exercise probability"])


@pytest.mark.parametrize(
    ("name", "traits", "samples"),
    [("pseudo", PseudoRandom, 255), ("low discrepancy", LowDiscrepancy, 255), ("one sample", PseudoRandom, 1)],
)
def test_basket_engines(
    name: str, traits: type[PseudoRandom | LowDiscrepancy], samples: int
) -> None:
    processes = _processes()
    european = MakeMCEuropeanBasketEngine(processes, traits).with_steps(2)
    american = MakeMCAmericanBasketEngine(processes, traits).with_steps(5).with_calibration_samples(512)
    _check(
        f"european basket/{name}",
        _basket(_EUROPEAN),
        lambda: european.with_samples(samples).with_seed(42).engine(),
    )
    _check(
        f"american basket/{name}",
        _basket(_AMERICAN),
        lambda: american.with_samples(samples).with_seed(42).engine(),
    )


@pytest.mark.parametrize(
    ("name", "traits", "bridge"),
    [("pseudo", PseudoRandom, False), ("low discrepancy", LowDiscrepancy, True)],
)
def test_hull_white_cap_engine(
    name: str, traits: type[PseudoRandom | LowDiscrepancy], bridge: bool
) -> None:
    cap, model = _cap()
    maker = MakeMCHullWhiteCapFloorEngine(model, traits).with_samples(255).with_seed(42)
    _check(f"cap/{name}", cap, maker.with_brownian_bridge(bridge).engine)


def test_no_tolerance_without_an_error_estimate() -> None:
    cap, model = _cap()
    _check(
        "cap/tolerance",
        cap,
        lambda: MakeMCHullWhiteCapFloorEngine(model, LowDiscrepancy).with_absolute_tolerance(0.1).engine(),
    )
    _check(
        "european basket/tolerance",
        _basket(_EUROPEAN),
        lambda: (
            MakeMCEuropeanBasketEngine(_processes(), LowDiscrepancy)
            .with_steps(2)
            .with_absolute_tolerance(0.1)
            .engine()
        ),
    )
    _check(
        "american basket/tolerance",
        _basket(_AMERICAN),
        lambda: (
            MakeMCAmericanBasketEngine(_processes(), LowDiscrepancy)
            .with_steps(5)
            .with_absolute_tolerance(0.1)
            .engine()
        ),
    )


@pytest.mark.parametrize(
    ("name", "traits", "digital"),
    [
        ("pseudo", PseudoRandom, False),
        ("low discrepancy", LowDiscrepancy, False),
        ("digital with control variate", PseudoRandom, True),
    ],
)
def test_american_engine(
    name: str, traits: type[PseudoRandom | LowDiscrepancy], digital: bool
) -> None:
    payoff = (
        CashOrNothingPayoff(OptionType.Put, 105.0, 10.0)
        if digital
        else PlainVanillaPayoff(OptionType.Put, 105.0)
    )
    maker = (
        MakeMCAmericanEngine(_process(100.0, 0.02, 0.05, 0.25), traits)
        .with_steps(5)
        .with_samples(255)
        .with_seed(42)
        .with_calibration_samples(512)
        .with_control_variate(digital)
    )
    _check(f"american/{name}", VanillaOption(payoff, _AMERICAN), maker.engine)


def _heston() -> HestonProcess:
    return HestonProcess(
        risk_free_rate=_flat(0.05),
        dividend_yield=_flat(0.02),
        s0=SimpleQuote(100.0),
        v0=0.09,
        kappa=1.15,
        theta=0.0348,
        sigma=0.39,
        rho=-0.64,
    )


def test_additional_results_of_the_geometric_asian_heston_engines() -> None:
    payoff = PlainVanillaPayoff(OptionType.Call, 100.0)
    discrete = DiscreteAveragingAsianOption(
        AverageType.Geometric,
        98.0 * 101.0,
        2,
        [_TODAY + 60, _TODAY + 200, _EXPIRY],
        payoff,
        _EUROPEAN,
    )
    discrete.set_pricing_engine(
        AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(_heston(), 90.0)
    )
    continuous = ContinuousAveragingAsianOption(AverageType.Geometric, payoff, _EUROPEAN)
    continuous.set_pricing_engine(
        AnalyticContinuousGeometricAveragePriceAsianHestonEngine(_heston(), 40, 90.0)
    )
    for name, option in {"discrete": discrete, "continuous": continuous}.items():
        expected = dict(_CASES[f"heston/{name}"])
        assert sorted(option.additional_results()) == expected.pop("names")
        for key, value in expected.items():
            result = option.result(key)
            if isinstance(value, list):
                for r, v in zip(result, cast("list[float]", value), strict=True):
                    tight(r, v)
            elif isinstance(result, Date):
                assert result.serial_number() == value
            else:
                tight(result, value)
