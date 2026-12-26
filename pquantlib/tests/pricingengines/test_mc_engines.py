"""The Monte Carlo engines with a fixed seed and few samples, with pseudo-random and with Sobol numbers.

References: ``migration-harness/cpp/probes/java/pricingengines/{monte_carlo,low_discrepancy}_engines_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.experimental.barrieroption.mc_double_barrier_engine import MakeMCDoubleBarrierEngine
from pquantlib.experimental.mcbasket.mc_american_path_engine import MakeMCAmericanPathEngine
from pquantlib.experimental.mcbasket.mc_path_basket_engine import MakeMCPathBasketEngine
from pquantlib.experimental.mcbasket.path_multi_asset_option import PathMultiAssetOption
from pquantlib.experimental.mcbasket.path_payoff import PathPayoff
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.basket_option import BasketOption, MaxBasketPayoff
from pquantlib.instruments.cliquet_option import CliquetOption
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.lookback_option import (
    ContinuousFixedLookbackOption,
    ContinuousFloatingLookbackOption,
    ContinuousPartialFixedLookbackOption,
    ContinuousPartialFloatingLookbackOption,
)
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.methods.montecarlo.lsm_basis_system import PolynomialType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    CashOrNothingPayoff,
    FloatingTypePayoff,
    OptionType,
    PercentageStrikePayoff,
    PlainVanillaPayoff,
)
from pquantlib.position import PositionType
from pquantlib.pricingengines.barrier.mc_barrier_engine import MakeMCBarrierEngine
from pquantlib.pricingengines.basket.mc_american_basket_engine import MakeMCAmericanBasketEngine
from pquantlib.pricingengines.basket.mc_european_basket_engine import MakeMCEuropeanBasketEngine
from pquantlib.pricingengines.cliquet.mc_performance_engine import MakeMCPerformanceEngine
from pquantlib.pricingengines.forward.mc_variance_swap_engine import MakeMCVarianceSwapEngine
from pquantlib.pricingengines.lookback.mc_lookback_engine import MakeMCLookbackEngine
from pquantlib.pricingengines.vanilla.mc_american_engine import MakeMCAmericanEngine
from pquantlib.pricingengines.vanilla.mc_digital_engine import MakeMCDigitalEngine
from pquantlib.pricingengines.vanilla.mc_european_engine import MakeMCEuropeanEngine
from pquantlib.pricingengines.vanilla.mc_european_gjr_garch_engine import MakeMCEuropeanGJRGARCHEngine
from pquantlib.pricingengines.vanilla.mc_heston_hull_white_engine import MakeMCHestonHullWhiteEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.gjr_garch_process import GJRGARCHProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.processes.hybrid_heston_hull_white_process import HybridHestonHullWhiteProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_PSEUDO: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/monte/carlo/engines")["cases"]
}
_SOBOL: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/low/discrepancy/engines")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_PUT: Final = PlainVanillaPayoff(OptionType.Put, 105.0)
_CALL: Final = PlainVanillaPayoff(OptionType.Call, 100.0)
_FLOATING: Final = FloatingTypePayoff(OptionType.Call)

type _Build = Callable[[Any], Any]
"""The steps, samples and seed that a builder of an engine gets."""


class _PathPayments(PathPayoff):
    """Pays 1 when the first asset is above 100, and the average at the end; can be exercised into the best asset."""

    def name(self) -> str:
        return "payments"

    def description(self) -> str:
        return "payments"

    def value(
        self,
        path: npt.NDArray[np.float64],
        forward_term_structures: Sequence[YieldTermStructure],
        payments: npt.NDArray[np.float64],
        exercises: npt.NDArray[np.float64],
        states: list[npt.NDArray[np.float64]],
    ) -> None:
        total = 0.0
        columns = path.shape[1]
        for i in range(columns):
            total += float(path[0, i] + path[1, i])
            payments[i] = 1.0 if path[0, i] > 100.0 else 0.0
            if len(exercises) > 0:
                exercises[i] = max(max(path[0, i], path[1, i]) - 105.0, 0.0)
            if len(states) > 0:
                states[i] = np.array([path[0, i] / 100.0, path[1, i] / 100.0])
        payments[columns - 1] += max(total / (2.0 * columns) - 100.0, 0.0)

    def basis_system_dimension(self) -> int:
        return 2


class _Market:
    """The processes and the instruments of both probes; one of them counts 365 days, the other one 360."""

    def __init__(self, day_counter: DayCounter, days: int, vol: float) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.dc, self.end, self.vol = day_counter, _TODAY + days, vol
        self.r, self.q = self.flat(0.05), self.flat(0.02)
        self.bs = self.process(100.0, vol)
        self.both = StochasticProcessArray([self.bs, self.process(95.0, 0.3)], [[1.0, 0.4], [0.4, 1.0]])
        self.garch = GJRGARCHProcess(
            risk_free_rate=self.r, dividend_yield=self.q, s0=SimpleQuote(100.0), v0=0.0001, omega=2.0e-6, alpha=0.024,
            beta=0.93, gamma=0.059, lambda_=0.1, days_per_year=365.0,
        )
        hull_white = HullWhiteForwardProcess(self.r, 0.05, 0.01)
        hull_white.set_forward_measure_time(day_counter.year_fraction(_TODAY, self.end))
        heston = HestonProcess(
            risk_free_rate=self.r, dividend_yield=self.q, s0=SimpleQuote(100.0), v0=0.06, kappa=1.5, theta=0.05,
            sigma=0.4, rho=-0.6,
        )
        self.hybrid = HybridHestonHullWhiteProcess(heston, hull_white, 0.2)

        european = EuropeanExercise(self.end)
        american = AmericanExercise(_TODAY, self.end)
        bermudan = BermudanExercise([_TODAY + 100, _TODAY + 230, self.end])
        self.european, self.early = VanillaOption(_PUT, european), VanillaOption(_PUT, american)
        self.some = VanillaOption(_PUT, bermudan)
        self.digital = VanillaOption(CashOrNothingPayoff(OptionType.Put, 95.0, 15.0), american)
        self.barrier = BarrierOption(BarrierType.DownOut, 85.0, 1.0, _CALL, european)
        self.baskets = [BasketOption(MaxBasketPayoff(_CALL), e) for e in (european, american, bermudan)]
        self.cliquet = CliquetOption(
            PercentageStrikePayoff(OptionType.Call, 1.05), european, [_TODAY + 90, _TODAY + 180]
        )
        self.lookbacks: dict[str, Instrument] = {
            "lookback fixed": ContinuousFixedLookbackOption(98.0, _CALL, european),
            "lookback floating": ContinuousFloatingLookbackOption(98.0, _FLOATING, european),
            "lookback partial fixed": ContinuousPartialFixedLookbackOption(_TODAY + 150, _CALL, european),
            "lookback partial floating": ContinuousPartialFloatingLookbackOption(
                98.0, 1.0, _TODAY + 150, _FLOATING, european
            ),
        }

    def flat(self, rate: float) -> FlatForward:
        return FlatForward.from_rate(_TODAY, rate, self.dc)

    def process(self, spot: float, vol: float, q: float = 0.02, r: float = 0.05) -> BlackScholesMertonProcess:
        return BlackScholesMertonProcess(
            x0=SimpleQuote(spot), dividend_ts=self.flat(q), risk_free_ts=self.flat(r),
            black_vol_ts=BlackConstantVol(
                reference_date=_TODAY, calendar=NullCalendar(), volatility=vol, day_counter=self.dc
            ),
        )

    def swap(self, strike: float) -> VarianceSwap:
        return VarianceSwap(PositionType.Long, strike, 1000.0, _TODAY, self.end)

    def smile(self) -> GeneralizedBlackScholesProcess:
        """The realized variance depends on the path when the volatility has a smile."""
        return GeneralizedBlackScholesProcess(
            x0=SimpleQuote(100.0), dividend_ts=self.q, risk_free_ts=self.r,
            black_vol_ts=self.bs.black_volatility(),
            local_vol_ts=FixedLocalVolSurface(
                reference_date=_TODAY, times=[0.25, 1.0, 2.0], strikes=[60.0, 100.0, 160.0],
                local_vol_matrix=np.array([[0.24, 0.23, 0.22], [0.21, 0.2, 0.2], [0.2, 0.19, 0.2]]),
                day_counter=self.dc,
            ),
        )

    def path(self) -> PathMultiAssetOption:
        return PathMultiAssetOption(_PathPayments(), [_TODAY + 90, _TODAY + 180, _TODAY + 270, _TODAY + 360])


def _engine(builder: Any) -> Any:
    name = next((n for n in ("engine", "build") if hasattr(builder, n)), "__call__")
    return getattr(builder, name)()


def _pseudo_random_cases(a: bool) -> dict[str, Callable[[], tuple[Instrument, Any]]]:
    m = _Market(Actual365Fixed(), 365, 0.25)

    def run(builder: Any) -> Any:
        return _engine(builder.with_antithetic_variate(a).with_samples(500).with_seed(42))

    def american(control: bool) -> Any:
        builder = MakeMCAmericanEngine(m.bs).with_steps(8).with_control_variate(control)
        return run(builder.with_calibration_samples(300))

    def bermudan() -> Any:
        builder = MakeMCAmericanEngine(m.bs).with_steps_per_year(7).with_antithetic_variate_calibration(not a)
        return run(builder.with_seed_calibration(7).with_polynomial_order(3).with_basis_system(PolynomialType.Laguerre))

    european = MakeMCEuropeanEngine(m.bs).with_steps_per_year(5).with_brownian_bridge()
    basket = MakeMCEuropeanBasketEngine(m.both).with_steps(3)
    early_basket = MakeMCAmericanBasketEngine(m.both).with_calibration_samples(300)
    cases: dict[str, Callable[[], tuple[Instrument, Any]]] = {
        "european": lambda: (m.european, run(MakeMCEuropeanEngine(m.bs).with_steps(4))),
        "european bridge": lambda: (m.european, run(european)),
        "digital": lambda: (m.digital, run(MakeMCDigitalEngine(m.bs).with_steps(6))),
        "barrier": lambda: (m.barrier, run(MakeMCBarrierEngine(m.bs).with_steps(6))),
        "barrier biased": lambda: (m.barrier, run(MakeMCBarrierEngine(m.bs).with_steps(6).with_bias())),
        "american": lambda: (m.early, american(False)),
        "american control": lambda: (m.early, american(True)),
        "american digital control": lambda: (m.digital, american(True)),
        "bermudan": lambda: (m.some, bermudan()),
        "performance": lambda: (m.cliquet, run(MakeMCPerformanceEngine(m.bs))),
        "variance swap": lambda: (m.swap(0.04), run(MakeMCVarianceSwapEngine(m.bs).with_steps(20))),
        "basket": lambda: (m.baskets[0], run(basket)),
        "basket bridge": lambda: (m.baskets[0], run(basket.with_brownian_bridge())),
        "american basket": lambda: (m.baskets[1], run(early_basket.with_steps(5))),
        "bermudan basket": lambda: (m.baskets[2], run(early_basket.with_steps_per_year(7))),
        "gjr-garch": lambda: (m.european, run(MakeMCEuropeanGJRGARCHEngine(m.garch).with_steps_per_year(20))),
        "heston hull-white": lambda: (m.european, run(MakeMCHestonHullWhiteEngine(m.hybrid).with_steps(6))),
        "heston hull-white control": lambda: (
            m.european, run(MakeMCHestonHullWhiteEngine(m.hybrid).with_steps(6).with_control_variate())
        ),
    }
    for name, option in m.lookbacks.items():
        cases[name] = lambda option=option: (
            option, run(MakeMCLookbackEngine(m.bs, type(option)).with_steps(10))  # pyright: ignore[reportArgumentType]
        )
    return cases


def _low_discrepancy_cases(a: bool) -> dict[str, Callable[[], tuple[Instrument, Any]]]:
    m = _Market(Actual360(), 360, 0.2)
    sobol = LowDiscrepancy

    def run(builder: Any, samples: int = 1023) -> Any:
        return _engine(builder.with_antithetic_variate(a).with_samples(samples).with_seed(42))

    def american(*traits: Any) -> Any:
        return MakeMCAmericanEngine(m.bs, *traits).with_steps(8).with_calibration_samples(511)

    def double_barrier(kind: DoubleBarrierType) -> tuple[Instrument, Any]:
        option = DoubleBarrierOption(kind, 80.0, 125.0, 1.0, _CALL, EuropeanExercise(m.end))
        return option, run(MakeMCDoubleBarrierEngine(m.bs, sobol).with_steps(12).with_brownian_bridge())

    early_basket = MakeMCAmericanBasketEngine(m.both, sobol).with_calibration_samples(511)
    hybrid = MakeMCHestonHullWhiteEngine(m.hybrid, sobol).with_steps(6)
    cases: dict[str, Callable[[], tuple[Instrument, Any]]] = {
        "european": lambda: (
            m.european, run(MakeMCEuropeanEngine(m.bs, sobol).with_steps(4).with_brownian_bridge())
        ),
        "american": lambda: (m.early, run(american(sobol))),
        "american control": lambda: (m.early, run(american(sobol).with_control_variate())),
        "american pseudo-random calibration": lambda: (
            m.early, run(american(sobol, PseudoRandom).with_seed_calibration(7))
        ),
        "american pseudo-random pricing": lambda: (m.early, run(american(PseudoRandom, sobol))),
        "bermudan": lambda: (
            m.some,
            run(MakeMCAmericanEngine(m.bs, sobol).with_steps_per_year(7).with_antithetic_variate_calibration(not a)),
        ),
        "basket": lambda: (m.baskets[0], run(MakeMCEuropeanBasketEngine(m.both, sobol).with_steps(3))),
        "american basket": lambda: (m.baskets[1], run(early_basket.with_steps(5))),
        "bermudan basket": lambda: (m.baskets[2], run(early_basket.with_steps_per_year(7))),
        "gjr-garch": lambda: (m.european, run(MakeMCEuropeanGJRGARCHEngine(m.garch, sobol).with_steps_per_year(20))),
        "heston hull-white": lambda: (m.european, run(hybrid)),
        "heston hull-white control": lambda: (m.european, run(hybrid.with_control_variate())),
        "variance swap": lambda: (m.swap(0.05), run(MakeMCVarianceSwapEngine(m.smile(), sobol).with_steps(20))),
        "performance": lambda: (m.cliquet, run(MakeMCPerformanceEngine(m.bs, sobol))),
        "double barrier in": lambda: double_barrier(DoubleBarrierType.KnockIn),
        "double barrier out": lambda: double_barrier(DoubleBarrierType.KnockOut),
        "path basket": lambda: (m.path(), run(MakeMCPathBasketEngine(m.both, sobol).with_steps(4))),
        "path basket pseudo-random": lambda: (
            m.path(), run(MakeMCPathBasketEngine(m.both).with_steps_per_year(6), samples=500)
        ),
        "american path": lambda: (
            m.path(), run(MakeMCAmericanPathEngine(m.both, sobol).with_steps(4).with_calibration_samples(511))
        ),
        "american path pseudo-random": lambda: (
            m.path(),
            run(MakeMCAmericanPathEngine(m.both).with_steps_per_year(6).with_calibration_samples(300), samples=500),
        ),
    }
    for name, option in m.lookbacks.items():
        cases[name] = lambda name=name, option=option: (
            option,
            run(
                MakeMCLookbackEngine(m.bs, type(option), sobol)  # pyright: ignore[reportArgumentType]
                .with_steps(10)
                .with_brownian_bridge(name == "lookback fixed")
            ),
        )
    return cases


def _named(cases: dict[str, Any]) -> list[str]:
    """The cases that are there with and without antithetic paths."""
    return [name for name in cases if name + " antithetic" in cases and not name.startswith("barrier ")]


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("name", [*_named(_PSEUDO), "barrier biased"])
def test_pseudo_random_numbers(name: str, antithetic: bool) -> None:
    expected = _PSEUDO[name + (" antithetic" if antithetic else "")]
    instrument, engine = _pseudo_random_cases(antithetic)[name]()
    instrument.set_pricing_engine(engine)

    def values() -> list[float]:
        found = [instrument.npv(), instrument.error_estimate()]
        return [*found, instrument.result("exerciseProbability")] if len(expected) == 3 else found

    check(outcome(values), expected, name)


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("name", _named(_SOBOL))
def test_low_discrepancy_numbers(name: str, antithetic: bool) -> None:
    expected = _SOBOL[name + (" antithetic" if antithetic else "")]
    instrument, engine = _low_discrepancy_cases(antithetic)[name]()
    _check_low_discrepancy(instrument, engine, expected, name)


def _check_low_discrepancy(instrument: Instrument, engine: Any, expected: dict[str, Any], name: str) -> None:
    instrument.set_pricing_engine(engine)
    seen: dict[str, Any] = {"NPV": instrument.npv(), "error": outcome(instrument.error_estimate)}
    if "exerciseProbability" in expected:
        seen["exerciseProbability"] = instrument.result("exerciseProbability")
    check(seen, expected, name)


@pytest.mark.parametrize("name", [n for n in _SOBOL if n.startswith("barrier ") and n != "barrier tolerance"])
def test_barriers_with_low_discrepancy_numbers(name: str) -> None:
    m = _Market(Actual360(), 360, 0.2)
    kind, level = (BarrierType.UpIn, 115.0) if "up-in" in name else (BarrierType.DownOut, 90.0)
    option = BarrierOption(kind, level, 1.0, _CALL, EuropeanExercise(m.end))
    builder = MakeMCBarrierEngine(m.bs, LowDiscrepancy).with_steps(6).with_brownian_bridge()
    builder = builder.with_antithetic_variate("antithetic" in name).with_bias("biased" in name)
    _check_low_discrepancy(option, builder.with_samples(1023).with_seed(5).engine(), _SOBOL[name], name)


@pytest.mark.parametrize("name", ["digital", "digital with bridge"])
def test_digitals_with_low_discrepancy_numbers(name: str) -> None:
    m = _Market(Actual360(), 360, 0.2)
    option = VanillaOption(
        CashOrNothingPayoff(OptionType.Put, 100.0, 15.0), AmericanExercise(_TODAY, _TODAY + 180)
    )
    builder = MakeMCDigitalEngine(m.process(105.0, 0.2, q=0.2, r=0.1), LowDiscrepancy).with_steps_per_year(24)
    engine = builder.with_brownian_bridge("bridge" in name).with_samples(1023).with_seed(1).engine()
    _check_low_discrepancy(option, engine, _SOBOL[name], name)


def test_no_tolerance_with_low_discrepancy_numbers() -> None:
    m = _Market(Actual360(), 360, 0.2)
    sobol = LowDiscrepancy
    builders: dict[str, Any] = {
        "european": MakeMCEuropeanEngine(m.bs, sobol),
        "american": MakeMCAmericanEngine(m.bs, sobol),
        "american pseudo-random calibration": MakeMCAmericanEngine(m.bs, sobol, PseudoRandom),
        "american pseudo-random pricing": MakeMCAmericanEngine(m.bs, PseudoRandom, sobol),
        "basket": MakeMCEuropeanBasketEngine(m.both, sobol),
        "american basket": MakeMCAmericanBasketEngine(m.both, sobol),
        "gjr-garch": MakeMCEuropeanGJRGARCHEngine(m.garch, sobol),
        "heston hull-white": MakeMCHestonHullWhiteEngine(m.hybrid, sobol),
        "variance swap": MakeMCVarianceSwapEngine(m.bs, sobol),
        "performance": MakeMCPerformanceEngine(m.bs, sobol),
        "lookback": MakeMCLookbackEngine(m.bs, ContinuousFixedLookbackOption, sobol),
        "double barrier": MakeMCDoubleBarrierEngine(m.bs, sobol),
        "path basket": MakeMCPathBasketEngine(m.both, sobol),
        "american path": MakeMCAmericanPathEngine(m.both, sobol),
    }
    others = {"barrier": MakeMCBarrierEngine(m.bs, sobol), "digital": MakeMCDigitalEngine(m.bs, sobol)}

    def refusal(builder: Any) -> str:
        try:
            builder.with_absolute_tolerance(0.01)
        except LibraryException as error:
            return str(error)
        return "no exception"

    assert {name: refusal(builder) for name, builder in builders.items()} == _SOBOL["refusals"]
    for name, builder in others.items():
        assert refusal(builder) == _SOBOL[name + " tolerance"]
