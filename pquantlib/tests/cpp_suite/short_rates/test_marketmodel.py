"""Forward rate market models: exact prices, callable swaps, Greeks and abcd volatilities.

# C++ parity: test-suite/marketmodel.cpp (v1.44.1).

The loops of C++ over models, factors, measures and evolvers are parameters here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pytest

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.legacy.libormarketmodels.lm_ext_lin_exp_vol_model import LmExtLinearExponentialVolModel
from pquantlib.math import ieee
from pquantlib.math.array import inner_product, total
from pquantlib.math.integrals.segment import SegmentIntegral
from pquantlib.math.interpolations.abcd_calibration import AbcdCalibration
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.math.statistics.sequence_statistics import SequenceStatisticsInc
from pquantlib.math.statistics.statistics import Statistics
from pquantlib.methods.montecarlo.parametric_exercise import generic_early_exercise_optimization
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.marketmodels.accounting_engine import AccountingEngine
from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
from pquantlib.models.marketmodels.browniangenerators.mt_brownian_generator import MTBrownianGeneratorFactory
from pquantlib.models.marketmodels.browniangenerators.sobol_brownian_generator import (
    SobolBrownianGenerator,
    SobolBrownianGeneratorFactory,
)
from pquantlib.models.marketmodels.callability.collect_node_data import (
    collect_node_data,
    generic_longstaff_schwartz_regression,
)
from pquantlib.models.marketmodels.callability.exercise_strategy import ExerciseStrategy
from pquantlib.models.marketmodels.callability.ls_strategy import LongstaffSchwartzExerciseStrategy
from pquantlib.models.marketmodels.callability.nothing_exercise_value import NothingExerciseValue
from pquantlib.models.marketmodels.callability.parametric_exercise_adapter import ParametricExerciseAdapter
from pquantlib.models.marketmodels.callability.swap_basis_system import SwapBasisSystem
from pquantlib.models.marketmodels.callability.swap_rate_trigger import SwapRateTrigger
from pquantlib.models.marketmodels.callability.triggered_swap_exercise import TriggeredSwapExercise
from pquantlib.models.marketmodels.callability.upper_bound_engine import UpperBoundEngine
from pquantlib.models.marketmodels.constrained_evolver import ConstrainedEvolver
from pquantlib.models.marketmodels.correlations.exp_correlations import exponential_forward_correlation
from pquantlib.models.marketmodels.correlations.time_homogeneous_forward_correlation import (
    TimeHomogeneousForwardCorrelation,
)
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import LMMDriftCalculator
from pquantlib.models.marketmodels.evolution_description import (
    EvolutionDescription,
    check_compatibility,
    is_in_money_market_measure,
    is_in_money_market_plus_measure,
    is_in_terminal_measure,
    money_market_measure,
    money_market_plus_measure,
    terminal_measure,
)
from pquantlib.models.marketmodels.evolver import MarketModelEvolver
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_balland import LogNormalFwdRateBalland
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_euler import LogNormalFwdRateEuler
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_euler_constrained import (
    LogNormalFwdRateEulerConstrained,
)
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_ipc import LogNormalFwdRateIpc
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_pc import LogNormalFwdRatePc
from pquantlib.models.marketmodels.evolvers.normal_fwd_rate_pc import NormalFwdRatePc
from pquantlib.models.marketmodels.evolvers.svdd_fwd_rate_pc import SVDDFwdRatePc
from pquantlib.models.marketmodels.evolvers.volprocesses.square_root_andersen import SquareRootAndersen
from pquantlib.models.marketmodels.forward_forward_mappings import ForwardForwardMappings
from pquantlib.models.marketmodels.market_model import MarketModel
from pquantlib.models.marketmodels.models.abcd_vol import AbcdVol
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.models.fwd_period_adapter import FwdPeriodAdapter
from pquantlib.models.marketmodels.models.fwd_to_cot_swap_adapter import FwdToCotSwapAdapter
from pquantlib.models.marketmodels.models.pseudo_root_facade import PseudoRootFacade
from pquantlib.models.marketmodels.multi_product import MarketModelMultiProduct
from pquantlib.models.marketmodels.pathwise_accounting_engine import (
    PathwiseAccountingEngine,
    PathwiseVegasAccountingEngine,
    PathwiseVegasOuterAccountingEngine,
)
from pquantlib.models.marketmodels.pathwise_multi_product import (
    MarketModelPathwiseMultiProduct,
    PathwiseCashFlow,
)
from pquantlib.models.marketmodels.pathwisegreeks.bump_instrument_jacobian import (
    Cap,
    OrthogonalizedBumpFinder,
    Swaption,
)
from pquantlib.models.marketmodels.pathwisegreeks.rate_pseudo_root_jacobian import (
    RatePseudoRootJacobian,
    RatePseudoRootJacobianAllElements,
    RatePseudoRootJacobianNumerical,
)
from pquantlib.models.marketmodels.pathwisegreeks.swaption_pseudo_jacobian import (
    CapPseudoDerivative,
    SwaptionPseudoDerivative,
)
from pquantlib.models.marketmodels.pathwisegreeks.vega_bump_cluster import VegaBumpCollection
from pquantlib.models.marketmodels.products.call_specified_multiproduct import CallSpecifiedMultiProduct
from pquantlib.models.marketmodels.products.exercise_adapter import ExerciseAdapter
from pquantlib.models.marketmodels.products.multiproduct_composite import MultiProductComposite
from pquantlib.models.marketmodels.products.multistep_coinitial_swaps import MultiStepCoinitialSwaps
from pquantlib.models.marketmodels.products.multistep_coterminal_swaps import MultiStepCoterminalSwaps
from pquantlib.models.marketmodels.products.multistep_coterminal_swaptions import MultiStepCoterminalSwaptions
from pquantlib.models.marketmodels.products.multistep_forwards import MultiStepForwards
from pquantlib.models.marketmodels.products.multistep_inverse_floater import MultiStepInverseFloater
from pquantlib.models.marketmodels.products.multistep_nothing import MultiStepNothing
from pquantlib.models.marketmodels.products.multistep_optionlets import MultiStepOptionlets
from pquantlib.models.marketmodels.products.multistep_pathwise_wrapper import MultiProductPathwiseWrapper
from pquantlib.models.marketmodels.products.multistep_period_caplet_swaptions import (
    MultiStepPeriodCapletSwaptions,
)
from pquantlib.models.marketmodels.products.multistep_swap import MultiStepSwap
from pquantlib.models.marketmodels.products.onestep_forwards import OneStepForwards
from pquantlib.models.marketmodels.products.onestep_optionlets import OneStepOptionlets
from pquantlib.models.marketmodels.products.pathwise_product_caplet import (
    MarketModelPathwiseMultiCaplet,
    MarketModelPathwiseMultiDeflatedCap,
    MarketModelPathwiseMultiDeflatedCaplet,
)
from pquantlib.models.marketmodels.products.pathwise_product_inverse_floater import (
    MarketModelPathwiseInverseFloater,
)
from pquantlib.models.marketmodels.products.pathwise_product_swaption import (
    MarketModelPathwiseCoterminalSwaptionsDeflated,
    MarketModelPathwiseCoterminalSwaptionsNumericalDeflated,
)
from pquantlib.models.marketmodels.proxy_greek_engine import ProxyGreekEngine
from pquantlib.models.marketmodels.swap_forward_mappings import SwapForwardMappings
from pquantlib.models.marketmodels.utilities import is_in_subset
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    black_formula,
    black_formula_vol_derivative,
)
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.abcd import AbcdFunction, AbcdSquared
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_MARKET_VOLS = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649,
    0.24066384, 0.24023111, 0.23900189, 0.23726699, 0.23522952, 0.23303022, 0.23076564,
    0.22850101, 0.22627951, 0.22412881, 0.22206569, 0.22009939,
]  # fmt: skip

_LONG_TERM_CORRELATION = 0.5
_BETA = 0.2
_MEASURE_OFFSET = 5
_SEED = 42
_PATHS = 32767
_TRAINING_PATHS = 8191
_DISPLACEMENT = 0.0
# How many forward rates the setup has.
_ALL_FACTORS = 9


class _ModelType(Enum):
    FlatVol = "flat volatility"
    AbcdVol = "abcd volatility"


class _Measure(Enum):
    ProductSuggested = "suggested measure"
    Terminal = "terminal measure"
    MoneyMarket = "money market measure"
    MoneyMarketPlus = "money market plus measure"


class _Evolver(Enum):
    Ipc = "Ipc"
    Balland = "Balland"
    Pc = "Pc"
    NormalPc = "NormalPc"


@dataclass(frozen=True)
class _Configuration:
    model: _ModelType
    factors: int
    measure: _Measure
    evolver: _Evolver

    def __str__(self) -> str:
        return f"{self.model.value}, {self.factors} factors, {self.measure.value}, {self.evolver.value}"


def _configurations(
    factors: Sequence[int],
    measures: Sequence[_Measure],
    evolvers: Sequence[_Evolver],
    models: Sequence[_ModelType] = tuple(_ModelType),
) -> list[_Configuration]:
    """What the loops of C++ run through: the last evolver needs the terminal measure."""
    return [
        _Configuration(model, number, measure, evolver)
        for model in models
        for number in factors
        for measure in measures
        for evolver in (evolvers if measure is _Measure.Terminal else evolvers[:-1])
    ]


_EVOLVERS = (_Evolver.Pc, _Evolver.Balland, _Evolver.Ipc)


class _Setup:
    """``setup()``, whose results are global variables in C++."""

    def __init__(self) -> None:
        today = ObservableSettings().evaluation_date_or_today()
        dates = Schedule.from_rule(
            today,
            today + Period(5, TimeUnit.Years),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        day_counter = SimpleDayCounter()
        self.rate_times = [day_counter.year_fraction(today, dates[i]) for i in range(1, len(dates))]
        self.payment_times = self.rate_times[1:]
        n = len(self.payment_times)
        assert n == _ALL_FACTORS
        self.accruals = [self.rate_times[i + 1] - self.rate_times[i] for i in range(n)]
        self.forwards = [0.03 + 0.0010 * i for i in range(n)]
        self.mean_forward = total(self.forwards) / n
        self.discounts = [0.95]
        for forward, accrual in zip(self.forwards, self.accruals, strict=True):
            self.discounts.append(self.discounts[-1] / (1.0 + forward * accrual))

        self.coterminal_swap_rates = [0.0] * n
        annuity = 0.0
        for i in reversed(range(n)):
            annuity += self.accruals[i] * self.discounts[i + 1]
            self.coterminal_swap_rates[i] = (self.discounts[i] - self.discounts[n]) / annuity

        self.volatilities = [
            forward * vol / (forward + _DISPLACEMENT)
            for forward, vol in zip(self.forwards, _MARKET_VOLS, strict=False)
        ]
        self.black_vols = _MARKET_VOLS[:n]
        self.normal_vols = [vol * forward for forward, vol in zip(self.forwards, _MARKET_VOLS, strict=False)]

    def market_model(
        self,
        log_normal: bool,
        evolution: EvolutionDescription,
        factors: int,
        model: _ModelType,
        forward_bump: float = 0.0,
        vol_bump: float = 0.0,
    ) -> MarketModel:
        forwards = [r + forward_bump for r in self.forwards]
        vols = [v + vol_bump for v in (self.volatilities if log_normal else self.normal_vols)]
        correlations = TimeHomogeneousForwardCorrelation(
            exponential_forward_correlation(evolution.rate_times(), _LONG_TERM_CORRELATION, _BETA),
            evolution.rate_times(),
        )
        displacements = [_DISPLACEMENT] * len(forwards)
        if model is _ModelType.FlatVol:
            return FlatVol(vols, correlations, evolution, factors, forwards, displacements)
        return AbcdVol(0.0, 0.0, 1.0, 1.0, vols, correlations, evolution, factors, forwards, displacements)

    def simulate(self, evolver: MarketModelEvolver, product: MarketModelMultiProduct) -> SequenceStatisticsInc:
        engine = AccountingEngine(evolver, product, self.discounts[evolver.numeraires()[0]])
        stats = SequenceStatisticsInc(product.number_of_products())
        engine.multiple_path_values(stats, _PATHS)
        return stats


def _make_measure(product: MarketModelMultiProduct, measure: _Measure) -> list[int]:
    evolution = product.evolution()
    if measure is _Measure.ProductSuggested:
        result = product.suggested_numeraires()
    elif measure is _Measure.Terminal:
        result = terminal_measure(evolution)
        assert is_in_terminal_measure(evolution, result)
    elif measure is _Measure.MoneyMarket:
        result = money_market_measure(evolution)
        assert is_in_money_market_measure(evolution, result)
    else:
        result = money_market_plus_measure(evolution, _MEASURE_OFFSET)
        assert is_in_money_market_plus_measure(evolution, result, _MEASURE_OFFSET)
    check_compatibility(evolution, result)
    assert is_in_terminal_measure(evolution, result) == (measure is _Measure.Terminal)
    return result


def _make_evolver(
    evolver: _Evolver,
    model: MarketModel,
    numeraires: list[int],
    generator_factory: BrownianGeneratorFactory,
    initial_step: int = 0,
) -> MarketModelEvolver:
    kinds = {
        _Evolver.Ipc: LogNormalFwdRateIpc,
        _Evolver.Balland: LogNormalFwdRateBalland,
        _Evolver.Pc: LogNormalFwdRatePc,
        _Evolver.NormalPc: NormalFwdRatePc,
    }
    return kinds[evolver](model, generator_factory, numeraires, initial_step)


def _sobol_factory(seed: int = _SEED) -> SobolBrownianGeneratorFactory:
    return SobolBrownianGeneratorFactory(SobolBrownianGenerator.Ordering.DIAGONAL, seed)


def _call(strike: float) -> PlainVanillaPayoff:
    return PlainVanillaPayoff(OptionType.Call, strike)


def _wrong_forwards_and_optionlets(
    s: _Setup,
    stats: SequenceStatisticsInc,
    forward_strikes: list[float],
    expected_caplets: list[float],
) -> list[str]:
    """``checkForwardsAndOptionlets`` and ``checkNormalForwardsAndOptionlets``."""
    n = len(s.forwards)
    results, errors = stats.mean(), stats.error_estimate()
    expected = [
        (s.forwards[i] - forward_strikes[i]) * s.accruals[i] * s.discounts[i + 1] for i in range(n)
    ] + expected_caplets
    deviations = [(r - e) / error for r, e, error in zip(results, expected, errors, strict=True)]
    threshold = 2.50
    names = [f"forward {i + 1}" for i in range(n)] + [f"caplet {i + 1}" for i in range(n)]
    wrong = [
        f"{name}: {r} instead of {e}, {d} standard errors"
        for name, r, e, d in zip(names, results, expected, deviations, strict=True)
        if not abs(d) <= threshold
    ]
    # As in C++, a new largest error is not looked at as the smallest one.
    smallest, largest = math.inf, -math.inf
    for deviation in (d for pair in zip(deviations[:n], deviations[n:], strict=True) for d in pair):
        if deviation > largest:
            largest = deviation
        elif deviation < smallest:
            smallest = deviation
    if smallest > 0.0 or largest < 0.0:
        wrong.append(f"all errors have the same sign: {deviations}")
    return wrong


def _one_step_product(s: _Setup) -> tuple[MultiProductComposite, list[float]]:
    forward_strikes = [forward + 0.01 for forward in s.forwards]
    product = MultiProductComposite()
    product.add(OneStepForwards(s.rate_times, s.accruals, s.payment_times, forward_strikes))
    product.add(OneStepOptionlets(s.rate_times, s.accruals, s.payment_times, [_call(f) for f in s.forwards]))
    product.finalize()
    return product, forward_strikes


@pytest.mark.parametrize(
    "configuration",
    _configurations([_ALL_FACTORS], [_Measure.MoneyMarket, _Measure.Terminal], _EVOLVERS),
    ids=str,
)
def test_one_step_forwards_and_optionlets(configuration: _Configuration) -> None:
    s = _Setup()
    product, forward_strikes = _one_step_product(s)
    numeraires = _make_measure(product, configuration.measure)
    model = s.market_model(True, product.evolution(), configuration.factors, configuration.model)
    evolver = _make_evolver(configuration.evolver, model, numeraires, MTBrownianGeneratorFactory(_SEED))
    expected = [
        BlackCalculator(
            _call(s.forwards[i] + _DISPLACEMENT),
            s.forwards[i] + _DISPLACEMENT,
            s.volatilities[i] * ieee.sqrt(s.rate_times[i]),
            s.discounts[i + 1] * s.accruals[i],
        ).value()
        for i in range(len(s.forwards))
    ]
    wrong = _wrong_forwards_and_optionlets(s, s.simulate(evolver, product), forward_strikes, expected)
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize(
    "configuration",
    _configurations([_ALL_FACTORS], [_Measure.MoneyMarket, _Measure.Terminal], [_Evolver.NormalPc]),
    ids=str,
)
def test_one_step_normal_forwards_and_optionlets(configuration: _Configuration) -> None:
    s = _Setup()
    product, forward_strikes = _one_step_product(s)
    numeraires = _make_measure(product, configuration.measure)
    model = s.market_model(False, product.evolution(), configuration.factors, configuration.model)
    evolver = _make_evolver(configuration.evolver, model, numeraires, MTBrownianGeneratorFactory(_SEED))
    expected = [
        bachelier_black_formula(
            OptionType.Call,
            s.forwards[i] + _DISPLACEMENT,
            s.forwards[i] + _DISPLACEMENT,
            s.normal_vols[i] * ieee.sqrt(s.rate_times[i]),
            s.discounts[i + 1] * s.accruals[i],
        )
        for i in range(len(s.forwards))
    ]
    wrong = _wrong_forwards_and_optionlets(s, s.simulate(evolver, product), forward_strikes, expected)
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("model_type", _ModelType, ids=lambda m: m.value)
def test_inverse_floater(model_type: _ModelType) -> None:
    s = _Setup()
    n = len(s.accruals)
    fixed_strikes = [0.1] * n
    fixed_multipliers = [2.0] * n
    floating_spreads = [0.002] * n
    product = MultiStepInverseFloater(
        s.rate_times,
        s.accruals,
        s.accruals,
        fixed_strikes,
        fixed_multipliers,
        floating_spreads,
        s.payment_times,
        True,
    )
    pathwise = MarketModelPathwiseInverseFloater(
        s.rate_times,
        s.accruals,
        s.accruals,
        fixed_strikes,
        fixed_multipliers,
        floating_spreads,
        s.payment_times,
        True,
    )
    composite = MultiProductComposite()
    composite.add(product)
    composite.add(MultiProductPathwiseWrapper(pathwise))
    composite.finalize()

    numeraires = _make_measure(product, _Measure.MoneyMarket)
    model = s.market_model(False, composite.evolution(), min(n, 3), model_type)
    evolver = _make_evolver(_Evolver.Pc, model, numeraires, MTBrownianGeneratorFactory(_SEED))
    stats = s.simulate(evolver, composite)

    true_price = 0.0
    for i in range(n):
        floating = s.accruals[i] * (s.forwards[i] + floating_spreads[i]) * s.discounts[i + 1]
        inverse = (
            2
            * s.accruals[i]
            * s.discounts[i + 1]
            * black_formula(
                OptionType.Put,
                fixed_strikes[i] / 2.0,
                s.forwards[i],
                ieee.sqrt(float(model.total_covariance(i)[i, i])),
            )
        )
        true_price += floating - inverse
    mean = stats.mean()
    error = (mean[0] - true_price) / stats.error_estimate()[0]
    assert abs(error) <= 4.0, f"{mean[0]} instead of {true_price}, {error} standard errors"
    assert abs(mean[0] - mean[1]) <= 1e-12, f"{mean[0]}, and {mean[1]} from the pathwise product"


@dataclass
class _SubProduct:
    """``SubProductExpectedValues``."""

    description: str
    error_threshold: float
    test_bias: bool = False
    values: list[float] = field(default_factory=list[float])


def _add_forwards(s: _Setup, product: MultiProductComposite) -> list[_SubProduct]:
    strikes = [forward + 0.01 for forward in s.forwards]
    product.add(MultiStepForwards(s.rate_times, s.accruals, s.payment_times, strikes))
    values = [
        (s.forwards[i] - strikes[i]) * s.accruals[i] * s.discounts[i + 1] for i in range(len(s.forwards))
    ]
    return [_SubProduct("forward", 2.50, values=values)]


def _add_optionlets(s: _Setup, product: MultiProductComposite) -> list[_SubProduct]:
    product.add(MultiStepOptionlets(s.rate_times, s.accruals, s.payment_times, [_call(f) for f in s.forwards]))
    values = [
        BlackCalculator(
            _call(s.forwards[i] + _DISPLACEMENT),
            s.forwards[i] + _DISPLACEMENT,
            s.volatilities[i] * ieee.sqrt(s.rate_times[i]),
            s.discounts[i + 1] * s.accruals[i],
        ).value()
        for i in range(len(s.forwards))
    ]
    return [_SubProduct("caplet", 2.50, values=values)]


def _add_coinitial_swaps(s: _Setup, product: MultiProductComposite) -> list[_SubProduct]:
    fixed_rate = 0.04
    product.add(MultiStepCoinitialSwaps(s.rate_times, s.accruals, s.accruals, s.payment_times, fixed_rate))
    values: list[float] = []
    value = 0.0
    for i, forward in enumerate(s.forwards):
        value += (forward - fixed_rate) * s.accruals[i] * s.discounts[i + 1]
        values.append(value)
    return [_SubProduct("coinitial swap", 2.32, values=values)]


def _add_coterminal_swaps_and_swaptions(s: _Setup, product: MultiProductComposite) -> list[_SubProduct]:
    fixed_rate = 0.04
    payoffs: list[StrikedTypePayoff] = [_call(forward) for forward in s.forwards]
    product.add(MultiStepCoterminalSwaps(s.rate_times, s.accruals, s.accruals, s.payment_times, fixed_rate))
    product.add(MultiStepCoterminalSwaptions(s.rate_times, s.rate_times, payoffs))

    state = LMMCurveState(s.rate_times)
    state.set_on_forward_rates(s.forwards)
    n = len(s.forwards)
    swaps = [
        state.coterminal_swap_annuity(0, i) * (rate - fixed_rate) * s.discounts[0]
        for i, rate in enumerate(list(state.coterminal_swap_rates()))
    ]

    finalized = product.clone()
    assert isinstance(finalized, MultiProductComposite)
    finalized.finalize()
    jacobian = SwapForwardMappings.coterminal_swap_zed_matrix(state, _DISPLACEMENT)
    model = s.market_model(True, finalized.evolution(), n, _ModelType.FlatVol)
    swaptions: list[float] = []
    for i in range(n):
        covariance = matrix_product(matrix_product(jacobian, model.total_covariance(i)), jacobian.T)
        swaptions.append(
            BlackCalculator(
                _call(s.forwards[i] + _DISPLACEMENT),
                s.coterminal_swap_rates[i] + _DISPLACEMENT,
                ieee.sqrt(float(covariance[i, i])),
                state.coterminal_swap_annuity(0, i) * s.discounts[0],
            ).value()
        )
    return [
        _SubProduct("coterminal swap", 2.32, values=swaps),
        _SubProduct("coterminal swaption", 2.32, values=swaptions),
    ]


def _wrong_composite_results(stats: SequenceStatisticsInc, sub_products: list[_SubProduct]) -> list[str]:
    """``checkMultiProductCompositeResults``."""
    results, errors = stats.mean(), stats.error_estimate()
    assert len(results) == sum(len(p.values) for p in sub_products)
    wrong: list[str] = []
    index = 0
    for p in sub_products:
        deviations: list[float] = []
        for j, value in enumerate(p.values):
            deviation = (results[index] - value) / errors[index]
            if not abs(deviation) <= p.error_threshold:
                wrong.append(
                    f"{p.description} {j + 1}: {results[index]} instead of {value}, {deviation} standard errors"
                )
            deviations.append(deviation)
            index += 1
        if p.test_bias and (min(deviations) > 0.0 or max(deviations) < 0.0):
            wrong.append(f"{p.description}: all errors have the same sign: {deviations}")
    return wrong


@pytest.mark.slow
@pytest.mark.parametrize(
    "configuration",
    _configurations(
        [4, 8, _ALL_FACTORS],
        [_Measure.Terminal, _Measure.MoneyMarketPlus, _Measure.MoneyMarket],
        _EVOLVERS,
    ),
    ids=str,
)
def test_all_multi_step_products(configuration: _Configuration) -> None:
    s = _Setup()
    product = MultiProductComposite()
    sub_products = [
        *_add_forwards(s, product),
        *_add_optionlets(s, product),
        *_add_coinitial_swaps(s, product),
        *_add_coterminal_swaps_and_swaptions(s, product),
    ]
    product.finalize()
    numeraires = _make_measure(product, configuration.measure)
    model = s.market_model(True, product.evolution(), configuration.factors, configuration.model)
    evolver = _make_evolver(configuration.evolver, model, numeraires, _sobol_factory())
    wrong = _wrong_composite_results(s.simulate(evolver, product), sub_products)
    assert not wrong, "\n".join(wrong)


def test_period_adapter() -> None:
    """Caplets and swaptions on rates of two periods, against the volatilities of the adapted models."""
    s = _Setup()
    period, offset = 2, 0
    state = LMMCurveState(s.rate_times)
    state.set_on_forward_rates(s.forwards)
    big = ForwardForwardMappings.restrict_curve_state(state, period, offset)
    n = big.number_of_rates()
    payment_times = big.rate_times()[:-1]
    product = MultiStepPeriodCapletSwaptions(
        s.rate_times,
        payment_times,
        payment_times,
        [_call(big.forward_rate(i)) for i in range(n)],
        [_call(big.coterminal_swap_rate(i)) for i in range(n)],
        period,
        offset,
    )
    model = s.market_model(True, product.evolution(), 5, _ModelType.AbcdVol)
    forward_model = FwdPeriodAdapter(model, period, offset, [])
    swap_model = FwdToCotSwapAdapter(forward_model)
    forward_covariance = forward_model.total_covariance(forward_model.number_of_steps() - 1)
    swap_covariance = swap_model.total_covariance(swap_model.number_of_steps() - 1)

    caplets: list[float] = []
    swaptions: list[float] = []
    for j in range(swap_model.number_of_rates()):
        caplets.append(
            BlackCalculator(
                _call(big.forward_rate(j) + _DISPLACEMENT),
                big.forward_rate(j) + _DISPLACEMENT,
                ieee.sqrt(float(forward_covariance[j, j])),
                s.discounts[0] * big.discount_ratio(j + 1, 0) * big.rate_taus()[j],
            ).value()
        )
        swaptions.append(
            BlackCalculator(
                _call(big.coterminal_swap_rate(j) + _DISPLACEMENT),
                big.coterminal_swap_rate(j) + _DISPLACEMENT,
                ieee.sqrt(float(swap_covariance[j, j])),
                s.discounts[0] * big.coterminal_swap_annuity(0, j),
            ).value()
        )

    evolver = _make_evolver(_Evolver.Pc, model, product.suggested_numeraires(), _sobol_factory())
    stats = s.simulate(evolver, product)
    results, errors = stats.mean(), stats.error_estimate()
    assert len(results) == 2 * n
    tolerance = 4
    wrong = [
        f"{name} {i % n + 1}: {results[i]} instead of about {expected}, {deviation} standard errors"
        for i, (name, expected) in enumerate(
            [("caplet", c) for c in caplets] + [("swaption", c) for c in swaptions]
        )
        if not abs(deviation := (results[i] - expected) / errors[i]) <= tolerance
    ]
    assert not wrong, "\n".join(wrong)


class _CallableSwap:
    """What the three cases of callable swaps have in common."""

    def __init__(self, s: _Setup) -> None:
        self.setup = s
        self.fixed_rate = 0.04
        self.payer_swap = MultiStepSwap(
            s.rate_times, s.accruals, s.accruals, s.payment_times, self.fixed_rate, True
        )
        self.receiver_swap = MultiStepSwap(
            s.rate_times, s.accruals, s.accruals, s.payment_times, self.fixed_rate, False
        )
        self.exercise_times = s.rate_times[:-1]
        self.naif_strategy = SwapRateTrigger(
            s.rate_times, [self.fixed_rate] * len(self.exercise_times), self.exercise_times
        )
        self.null_rebate = NothingExerciseValue(s.rate_times)
        self.control = NothingExerciseValue(s.rate_times)
        self.dummy_product = CallSpecifiedMultiProduct(
            self.receiver_swap, self.naif_strategy, ExerciseAdapter(self.null_rebate)
        )
        self.evolution = self.dummy_product.evolution()

    def prepare(self, configuration: _Configuration) -> tuple[MarketModel, list[int], MarketModelEvolver]:
        numeraires = _make_measure(self.dummy_product, configuration.measure)
        model = self.setup.market_model(True, self.evolution, configuration.factors, configuration.model)
        return model, numeraires, _make_evolver(configuration.evolver, model, numeraires, _sobol_factory())

    def lower_bound_errors(self, evolver: MarketModelEvolver, strategy: ExerciseStrategy) -> list[str]:
        """Evolves the two swaps, the Bermudan swaption and the callable swap together.

        # C++ parity: ``checkCallableSwap``.
        """
        products = MultiProductComposite()
        products.add(self.payer_swap)
        products.add(self.receiver_swap)
        # The Bermudan swaption to enter into the payer swap.
        products.add(CallSpecifiedMultiProduct(MultiStepNothing(self.evolution), strategy, self.payer_swap))
        products.add(CallSpecifiedMultiProduct(self.receiver_swap, strategy, ExerciseAdapter(self.null_rebate)))
        products.finalize()
        payer, receiver, bermudan, callable_swap = self.setup.simulate(evolver, products).mean()

        tolerance = 1.1e-15
        wrong: list[str] = []
        if not abs(receiver + payer) <= tolerance:
            wrong.append(f"payer swap {payer} and receiver swap {receiver}")
        if not bermudan >= 0.0:
            wrong.append(f"negative value of the Bermudan option: {bermudan}")
        if not callable_swap >= receiver:
            wrong.append(f"callable receiver swap {callable_swap}, plain receiver swap {receiver}")
        if not abs(receiver + bermudan - callable_swap) <= tolerance:
            wrong.append(
                f"receiver swap {receiver} and Bermudan {bermudan} are {receiver + bermudan}, "
                f"not {callable_swap}: error {receiver + bermudan - callable_swap}"
            )
        return wrong

    def upper_bound(
        self,
        configuration: _Configuration,
        model: MarketModel,
        numeraires: list[int],
        strategy: ExerciseStrategy,
    ) -> tuple[float, float]:
        """The value of Andersen and Broadie above the lower one. C++ only prints it."""
        evolver = _make_evolver(configuration.evolver, model, numeraires, _sobol_factory(_SEED + 142))
        inner_evolvers = [
            _make_evolver(configuration.evolver, model, numeraires, MTBrownianGeneratorFactory(_SEED + i), i)
            for i, is_exercise_time in enumerate(
                is_in_subset(self.evolution.evolution_times(), strategy.exercise_times())
            )
            if is_exercise_time
        ]
        engine = UpperBoundEngine(
            evolver,
            inner_evolvers,
            self.receiver_swap,
            self.null_rebate,
            self.receiver_swap,
            self.null_rebate,
            strategy,
            self.setup.discounts[evolver.numeraires()[0]],
        )
        stats = Statistics()
        engine.multiple_path_values(stats, 255, 256)
        return stats.mean(), stats.error_estimate()


@pytest.mark.slow
@pytest.mark.parametrize(
    "configuration", _configurations([4, _ALL_FACTORS], [_Measure.MoneyMarketPlus], _EVOLVERS), ids=str
)
def test_callable_swap_naif(configuration: _Configuration) -> None:
    swap = _CallableSwap(_Setup())
    model, numeraires, evolver = swap.prepare(configuration)
    wrong = swap.lower_bound_errors(evolver, swap.naif_strategy)
    assert not wrong, "\n".join(wrong)
    swap.upper_bound(configuration, model, numeraires, swap.naif_strategy)


@pytest.mark.slow
@pytest.mark.parametrize(
    "configuration", _configurations([4, _ALL_FACTORS], [_Measure.MoneyMarket], _EVOLVERS), ids=str
)
def test_callable_swap_ls(configuration: _Configuration) -> None:
    s = _Setup()
    swap = _CallableSwap(s)
    model, numeraires, evolver = swap.prepare(configuration)
    basis_system = SwapBasisSystem(s.rate_times, swap.exercise_times)
    data = collect_node_data(
        evolver, swap.receiver_swap, basis_system, swap.null_rebate, swap.control, _TRAINING_PATHS
    )
    coefficients, _ = generic_longstaff_schwartz_regression(data)
    strategy = LongstaffSchwartzExerciseStrategy(
        basis_system, coefficients, swap.evolution, numeraires, swap.null_rebate, swap.control
    )
    wrong = swap.lower_bound_errors(evolver, strategy)
    assert not wrong, "\n".join(wrong)
    swap.upper_bound(configuration, model, numeraires, strategy)


@pytest.mark.slow
@pytest.mark.parametrize(
    "configuration", _configurations([4, 8, _ALL_FACTORS], [_Measure.Terminal], _EVOLVERS), ids=str
)
def test_callable_swap_anderson(configuration: _Configuration) -> None:
    """# C++ parity: a template of the suite ``CallableSwapAnderson``, for the models and factors here."""
    s = _Setup()
    swap = _CallableSwap(s)
    model, numeraires, evolver = swap.prepare(configuration)
    parametric_form = TriggeredSwapExercise(
        s.rate_times, swap.exercise_times, [swap.fixed_rate] * len(swap.exercise_times)
    )
    data = collect_node_data(
        evolver, swap.receiver_swap, parametric_form, swap.null_rebate, swap.control, _TRAINING_PATHS
    )
    parameters: list[list[float]] = []
    generic_early_exercise_optimization(
        data, parametric_form, parameters, EndCriteria(1000, 100, 1e-8, 1e-16, 1e-8), Simplex(0.01)
    )
    strategy = ParametricExerciseAdapter(parametric_form, parameters)
    wrong = swap.lower_bound_errors(evolver, strategy)
    assert not wrong, "\n".join(wrong)
    swap.upper_bound(configuration, model, numeraires, strategy)


@pytest.mark.slow
@pytest.mark.parametrize("factors", [4, 8, _ALL_FACTORS])
def test_greeks(factors: int) -> None:
    """Digital caplets by partial proxy simulation. C++ prints the numbers and compares nothing."""
    s = _Setup()
    n = len(s.forwards)
    payoffs = [CashOrNothingPayoff(OptionType.Call, forward, 0.01) for forward in s.forwards]
    displaced_payoffs = [
        CashOrNothingPayoff(OptionType.Call, forward + _DISPLACEMENT, 0.01) for forward in s.forwards
    ]
    product = MultiStepOptionlets(s.rate_times, s.accruals, s.payment_times, payoffs)
    evolution = product.evolution()
    numeraires = _make_measure(product, _Measure.MoneyMarket)
    generator_factory = _sobol_factory()
    evolver = LogNormalFwdRateEuler(
        s.market_model(True, evolution, factors, _ModelType.AbcdVol), generator_factory, numeraires
    )
    start = list(range(len(evolution.evolution_times())))
    end = [i + 1 for i in start]

    def constrained(forward_bump: float, vol_bump: float) -> ConstrainedEvolver:
        result = LogNormalFwdRateEulerConstrained(
            s.market_model(True, evolution, factors, _ModelType.AbcdVol, forward_bump, vol_bump),
            generator_factory,
            numeraires,
        )
        result.set_constraint_type(start, end)
        return result

    forward_bump = 1.0e-6
    vol_bump = 1.0e-4
    constrained_evolvers = [
        [constrained(-forward_bump, 0.0), constrained(forward_bump, 0.0)],
        [constrained(0.0, -vol_bump), constrained(0.0, vol_bump)],
    ]
    square = forward_bump * forward_bump
    weights = [
        [
            [0.0, -1.0 / (2.0 * forward_bump), 1.0 / (2.0 * forward_bump)],
            [-2.0 / square, 1.0 / square, 1.0 / square],
        ],
        [[0.0, -1.0 / (2.0 * vol_bump), 1.0 / (2.0 * vol_bump)]],
    ]
    engine = ProxyGreekEngine(
        evolver, constrained_evolvers, weights, start, end, product, s.discounts[evolver.numeraires()[0]]
    )
    stats = SequenceStatisticsInc(product.number_of_products())
    delta, gamma, vega = (SequenceStatisticsInc(product.number_of_products()) for _ in range(3))
    engine.multiple_path_values(stats, [[delta, gamma], [vega]], _PATHS)

    def prices(bump: float) -> list[float]:
        result: list[float] = []
        discount = s.discounts[0]
        for i in range(n):
            tau = s.rate_times[i + 1] - s.rate_times[i]
            forward = s.forwards[i] + bump
            discount /= 1.0 + forward * tau
            std_dev = s.volatilities[i] * ieee.sqrt(s.rate_times[i])
            result.append(BlackCalculator(displaced_payoffs[i], forward, std_dev, discount * tau).value())
        return result

    plus, price, minus = prices(forward_bump), prices(0.0), prices(-forward_bump)
    lines: list[str] = []
    for i in range(product.number_of_products()):
        expected = {
            "value": (stats, price[i]),
            "delta": (delta, (plus[i] - minus[i]) / (2.0 * forward_bump)),
            "gamma": (gamma, (plus[i] - 2 * price[i] + minus[i]) / square),
        }
        for name, (statistics, number) in expected.items():
            mean, error = statistics.mean()[i], statistics.error_estimate()[i]
            lines.append(f"caplet {i + 1}: {name} {mean} +- {error}, {(mean - number) / error} s.e.")
        lines.append(f"caplet {i + 1}: vega {vega.mean()[i]} +- {vega.error_estimate()[i]}")
    print("\n".join(lines))


@pytest.mark.parametrize("which", ["not deflated", "deflated"])
def test_pathwise_greeks(which: str) -> None:
    """Prices and deltas of caplets by the pathwise method, against Black's formula."""
    s = _Setup()
    n = len(s.forwards)
    product: MarketModelPathwiseMultiProduct = (
        MarketModelPathwiseMultiDeflatedCaplet(s.rate_times, s.accruals, s.payment_times, s.forwards)
        if which == "deflated"
        else MarketModelPathwiseMultiCaplet(s.rate_times, s.accruals, s.payment_times, s.forwards)
    )
    dummy = MultiStepOptionlets(s.rate_times, s.accruals, s.payment_times, [_call(f) for f in s.forwards])
    numeraires = _make_measure(dummy, _Measure.MoneyMarket)
    model = s.market_model(True, product.evolution(), 2, _ModelType.AbcdVol)
    evolver = LogNormalFwdRateEuler(model, MTBrownianGeneratorFactory(_SEED), numeraires)
    products = product.number_of_products()
    stats = SequenceStatisticsInc(products * (n + 1))
    engine = PathwiseAccountingEngine(evolver, product, model, s.discounts[evolver.numeraires()[0]])
    engine.multiple_path_values(stats, _PATHS)
    means, errors = stats.mean(), stats.error_estimate()

    def price(k: int, forward: float, discount: float) -> float:
        """With displacement 0 the strike of the displaced payoff is the one of the product."""
        tau = s.rate_times[k + 1] - s.rate_times[k]
        std_dev = s.volatilities[k] * ieee.sqrt(s.rate_times[k])
        return BlackCalculator(_call(s.forwards[k] + _DISPLACEMENT), forward, std_dev, discount * tau).value()

    def bumped_prices(i: int, bump: float) -> list[float]:
        result: list[float] = []
        discount = s.discounts[0]
        for j, rate in enumerate(s.forwards):
            forward = rate + bump if i == j else rate
            discount /= 1.0 + forward * (s.rate_times[j + 1] - s.rate_times[j])
            result.append(price(j, forward, discount))
        return result

    forward_bump = 1.0e-6
    model_deltas = [
        [(up - down) / (2 * forward_bump) for up, down in zip(plus, minus, strict=True)]
        for plus, minus in ((bumped_prices(i, forward_bump), bumped_prices(i, -forward_bump)) for i in range(n))
    ]
    limit = 3.5
    wrong: list[str] = []
    for i in range(products):
        model_price = price(i, s.forwards[i], s.discounts[i + 1])
        deviation = (means[i] - model_price) / errors[i]
        if not abs(deviation) <= limit:
            wrong.append(f"caplet {i}: {means[i]} instead of {model_price}, {deviation} standard errors")
        for j in range(n):
            index = (i + 1) * products + j
            delta, model_delta = means[index], model_deltas[j][i]
            if errors[index] > 0.0:
                deviation = (delta - model_delta) / errors[index]
            else:
                deviation = 0.0 if abs(model_delta - delta) < 1e-10 else 100.0
            if not abs(deviation) <= limit:
                wrong.append(f"caplet {i}, delta {j}: {delta} instead of {model_delta}, {deviation} standard errors")
    assert not wrong, "\n".join(wrong)


class _PathwiseVegas:
    """The setup of ``testPathwiseVegas``."""

    def __init__(self) -> None:
        s = _Setup()
        self.setup = s
        self.product = MultiStepOptionlets(
            s.rate_times, s.accruals, s.payment_times, [_call(f) for f in s.forwards]
        )
        self.caplets = MarketModelPathwiseMultiCaplet(s.rate_times, s.accruals, s.payment_times, s.forwards)
        self.caplets_deflated = MarketModelPathwiseMultiDeflatedCaplet(
            s.rate_times, s.accruals, s.payment_times, s.forwards
        )
        self.evolution = self.product.evolution()
        self.rates = self.evolution.number_of_rates()
        self.steps = self.evolution.number_of_steps()
        self.numeraires = _make_measure(self.product, _Measure.MoneyMarket)

    def model(self, factors: int) -> MarketModel:
        return self.setup.market_model(True, self.evolution, factors, _ModelType.AbcdVol)

    def rate_ranges(self) -> list[tuple[int, int]]:
        return [(start, end) for start in range(1, self.rates - 1) for end in range(start + 1, self.rates)]

    def vega_bumps(self, factors: int) -> list[list[Matrix]]:
        """By step and bump the change of the pseudo-root."""
        bump_size = 1e-2
        increment = 1 + self.steps // 3
        result: list[list[Matrix]] = []
        for step in range(self.steps):
            bumps: list[Matrix] = []
            for k in range(0, self.rates, increment):
                for f in range(min(2, factors)):  # doing all possible vegas is combinatorially explosive
                    for m in range(self.steps):
                        bump = np.zeros((self.rates, factors))
                        if step == m and k >= step:
                            bump[k, f] = bump_size
                        bumps.append(bump)
            result.append(bumps)
        return result

    def caplet_prices(self, strikes: list[float], variances: Sequence[float]) -> list[float]:
        s = self.setup
        return [
            BlackCalculator(
                _call(strikes[r] + _DISPLACEMENT),
                s.forwards[r],
                ieee.sqrt(float(variances[r])),
                s.discounts[r + 1] * (s.rate_times[r + 1] - s.rate_times[r]),
            ).value()
            for r in range(self.rates)
        ]

    def analytic_vegas(self, model: MarketModel, strikes: list[float]) -> list[list[float]]:
        """By bump the changes of the prices of the caplets."""
        prices = self.caplet_prices(strikes, model.total_covariance(self.steps - 1).diagonal().tolist())
        bumps = self.vega_bumps(model.number_of_factors())
        result: list[list[float]] = []
        for b in range(len(bumps[0])):
            variances = [0.0] * self.rates
            for step in range(self.steps):
                rows = (model.pseudo_root(step) + bumps[step][b]).tolist()
                for rate in range(step, self.rates):
                    variances[rate] += inner_product(rows[rate], rows[rate])
            bumped = self.caplet_prices(strikes, variances)
            result.append([x - y for x, y in zip(bumped, prices, strict=True)])
        return result


_PSEUDO_ROOT_BUMP = 1e-7


def _bumped_models(model: MarketModel) -> Iterator[tuple[int, int, int, MarketModel, MarketModel]]:
    """Each element of the pseudo-roots with the models for which it is a bit larger and a bit smaller."""
    pseudo_roots = [np.array(model.pseudo_root(k)) for k in range(model.number_of_steps())]

    def bumped() -> MarketModel:
        return PseudoRootFacade(
            pseudo_roots, model.evolution().rate_times(), model.initial_rates(), model.displacements()
        )

    for step in range(model.number_of_steps()):
        for rate in range(model.number_of_rates()):
            for f in range(model.number_of_factors()):
                element = (rate, f)
                pseudo_roots[step][element] += _PSEUDO_ROOT_BUMP
                up = bumped()
                pseudo_roots[step][element] -= _PSEUDO_ROOT_BUMP
                pseudo_roots[step][element] -= _PSEUDO_ROOT_BUMP
                down = bumped()
                pseudo_roots[step][element] += _PSEUDO_ROOT_BUMP
                yield step, rate, f, up, down


def _wrong_swaption_pseudo_derivatives(v: _PathwiseVegas) -> list[str]:
    """The derivatives of the implied volatility of a swaption with respect to the pseudo-roots."""
    model = v.model(3)
    start, end = min(1, v.rates - 2), v.rates - 1
    derivative = SwaptionPseudoDerivative(model, start, end)
    wrong: list[str] = []
    for step, rate, f, up, down in _bumped_models(model):
        up_volatility = SwapForwardMappings.swaption_implied_volatility(up, start, end)
        down_volatility = SwapForwardMappings.swaption_implied_volatility(down, start, end)
        numerical = (up_volatility - down_volatility) / (2.0 * _PSEUDO_ROOT_BUMP)
        analytic = float(derivative.volatility_derivative(step)[rate, f])
        if not abs(numerical - analytic) <= 1e-8:
            wrong.append(f"step {step}, rate {rate}, factor {f}: {analytic}, and numerically {numerical}")
    return wrong


def _wrong_cap_price_derivatives(v: _PathwiseVegas) -> list[str]:
    """The derivatives of the prices of caps with respect to the pseudo-roots, and the implied volatilities."""
    s = v.setup
    model = v.model(3)
    strike = s.mean_forward
    taus = model.evolution().rate_taus()
    displacements = model.displacements()

    def price(k: int, std_dev: float) -> float:
        annuity = s.discounts[k + 1] * taus[k]
        return black_formula(OptionType.Call, strike, s.forwards[k], std_dev, annuity, displacements[k])

    wrong: list[str] = []
    last_step = v.steps - 1
    for start, end in v.rate_ranges():
        derivative = CapPseudoDerivative(model, strike, start, end, 0.95)
        for step, rate, f, up, down in _bumped_models(model):
            up_covariance, down_covariance = up.total_covariance(last_step), down.total_covariance(last_step)
            numerical = 0.0
            for k in range(start, end):
                up_price = price(k, ieee.sqrt(float(up_covariance[k, k])))
                down_price = price(k, ieee.sqrt(float(down_covariance[k, k])))
                numerical += (up_price - down_price) / (2.0 * _PSEUDO_ROOT_BUMP)
            analytic = float(derivative.price_derivative(step)[rate, f])
            if not abs(numerical - analytic) <= 1e-8:
                wrong.append(
                    f"cap {start} to {end}, step {step}, rate {rate}, factor {f}: "
                    f"{analytic}, and numerically {numerical}"
                )

        volatility = derivative.implied_volatility()
        covariance = model.total_covariance(last_step)
        constant, variable = 0.0, 0.0
        for m in range(start, end):
            constant += price(m, volatility * ieee.sqrt(s.rate_times[m]))
            variable += price(m, ieee.sqrt(float(covariance[m, m])))
        if not abs(variable - constant) <= 1e-5:
            wrong.append(f"cap {start} to {end}: {variable}, and with the implied volatility {constant}")
    return wrong


def _wrong_cap_volatility_derivatives(v: _PathwiseVegas) -> list[str]:
    """The derivatives of the implied volatilities of caps with respect to the pseudo-roots."""
    model = v.model(3)
    strike = v.setup.mean_forward
    wrong: list[str] = []
    for start, end in v.rate_ranges():
        derivative = CapPseudoDerivative(model, strike, start, end, 0.95)
        for step, rate, f, up, down in _bumped_models(model):
            up_volatility = CapPseudoDerivative(up, strike, start, end, 0.95).implied_volatility()
            down_volatility = CapPseudoDerivative(down, strike, start, end, 0.95).implied_volatility()
            numerical = (up_volatility - down_volatility) / (2.0 * _PSEUDO_ROOT_BUMP)
            analytic = float(derivative.volatility_derivative(step)[rate, f])
            if not abs(numerical - analytic) <= 1e-5 * 10:
                wrong.append(
                    f"cap {start} to {end}, step {step}, rate {rate}, factor {f}: "
                    f"{analytic}, and numerically {numerical}"
                )
    return wrong


class _RateJacobians:
    """The derivatives of the new rates of a step with respect to the pseudo-root, by the three classes."""

    bump = 1e-6

    def __init__(self, v: _PathwiseVegas, model: MarketModel) -> None:
        factors = model.number_of_factors()
        self.rates = v.rates
        self.alive = v.evolution.first_alive_rate()
        taus = v.evolution.rate_taus()
        self.bumps: list[Matrix] = []
        for k in range(v.rates):
            for f in range(factors):
                matrix = np.zeros((v.rates, factors))
                matrix[k, f] = self.bump
                self.bumps.append(matrix)
        bumps_down = [-m for m in self.bumps]
        displacements = model.displacements()
        self.analytic: list[RatePseudoRootJacobian] = []
        self.all_elements: list[RatePseudoRootJacobianAllElements] = []
        self.numerical_up: list[RatePseudoRootJacobianNumerical] = []
        self.numerical_down: list[RatePseudoRootJacobianNumerical] = []
        for i in range(v.steps):
            root = model.pseudo_root(i)
            first, numeraire = self.alive[i], v.numeraires[i]
            self.analytic.append(
                RatePseudoRootJacobian(root, first, numeraire, taus, self.bumps, displacements)
            )
            self.all_elements.append(RatePseudoRootJacobianAllElements(root, first, numeraire, taus, displacements))
            self.numerical_up.append(
                RatePseudoRootJacobianNumerical(root, first, numeraire, taus, self.bumps, displacements)
            )
            self.numerical_down.append(
                RatePseudoRootJacobianNumerical(root, first, numeraire, taus, bumps_down, displacements)
            )
        self.b, self.b_up, self.b_down, self.b_elements = (np.zeros((len(self.bumps), v.rates)) for _ in range(4))
        self.elements = [np.zeros((v.rates, factors)) for _ in range(v.rates)]

    def errors(
        self,
        step: int,
        old_rates: list[float],
        discounts: list[float],
        new_rates: list[float],
        gaussians: list[float],
    ) -> dict[str, Matrix]:
        """The differences of the two analytic jacobians from the numerical one."""
        self.analytic[step].get_bumps(old_rates, discounts, new_rates, gaussians, self.b)
        self.all_elements[step].get_bumps(old_rates, discounts, new_rates, gaussians, self.elements)
        self.numerical_up[step].get_bumps(old_rates, discounts, new_rates, gaussians, self.b_up)
        self.numerical_down[step].get_bumps(old_rates, discounts, new_rates, gaussians, self.b_down)
        for i, bump in enumerate(self.bumps):
            first = self.alive[i]
            for j, element in enumerate(self.elements):
                products = (bump[first:] * element[first:]).ravel().tolist()
                self.b_elements[i, j] = total(products) if j >= first else 0.0
        numerical = (self.b_up - self.b_down) / (2 * self.bump)
        return {
            "jacobian": self.b / self.bump - numerical,
            "jacobian of all elements": self.b_elements / self.bump - numerical,
        }


def _wrong_rate_jacobians(v: _PathwiseVegas) -> list[str]:
    """The derivatives of the rates of each step of some paths with respect to the pseudo-roots."""
    model = v.model(1)
    jacobians = _RateJacobians(v, model)
    # How many times the bump size squared the numerical differentiation may differ by.
    multiplier = 50
    limit = multiplier * jacobians.bump * jacobians.bump
    taus = v.evolution.rate_taus()
    factory = MTBrownianGeneratorFactory(_SEED)
    generator = factory.create(1, v.steps)
    evolver = LogNormalFwdRateEuler(model, factory, v.numeraires)
    product = v.product
    number_of_cash_flows = [0] * product.number_of_products()
    cash_flows = [
        [product.CashFlow() for _ in range(product.max_number_of_cash_flows_per_product_per_step())]
        for _ in range(product.number_of_products())
    ]
    gaussians = [0.0]

    wrong: list[str] = []
    for path in range(10):
        evolver.start_new_path()
        product.reset()
        generator.next_path()
        new_rates = list(model.initial_rates())
        step = 0
        done = False
        while not done:
            old_rates = new_rates
            evolver.advance_step()
            done = product.next_time_step(evolver.current_state(), number_of_cash_flows, cash_flows)
            new_rates = list(evolver.current_state().forward_rates())
            discounts = [1.0, *(1.0 / (1 + rate * tau) for rate, tau in zip(old_rates, taus, strict=True))]
            generator.next_step(gaussians)
            for name, errors in jacobians.errors(step, old_rates, discounts, new_rates, gaussians).items():
                wrong.extend(
                    f"{name}, path {path}, step {step}, bump {i}, rate {j}: error {errors[i, j]}"
                    for i, j in np.argwhere(~(np.abs(errors) <= limit)).tolist()
                )
            step += 1
    return wrong


def _standard_errors(difference: float, standard_error: float) -> float:
    """The quotient, which C++ takes only for a difference; it is infinite where the standard error is zero."""
    if difference == 0.0:
        return 0.0
    return abs(difference / standard_error) if standard_error != 0.0 else math.inf


def _wrong_caplet_vegas(v: _PathwiseVegas) -> list[str]:
    return _wrong_simulated_vegas(v, v.caplets)


def _wrong_deflated_caplet_vegas(v: _PathwiseVegas) -> list[str]:
    return _wrong_simulated_vegas(v, v.caplets_deflated)


def _wrong_simulated_vegas(v: _PathwiseVegas, product: MarketModelPathwiseMultiProduct) -> list[str]:
    """The vegas of caplets of a simulation, and the other results against the engine without vegas."""
    model = v.model(1)
    bumps = v.vega_bumps(1)
    evolver = LogNormalFwdRateEuler(model, MTBrownianGeneratorFactory(_SEED), v.numeraires)
    initial_value = v.setup.discounts[evolver.numeraires()[0]]
    values: list[float] = []
    errors: list[float] = []
    PathwiseVegasAccountingEngine(evolver, product, model, bumps, initial_value).multiple_path_values(
        values, errors, _PATHS
    )
    wrong: list[str] = []
    products = product.number_of_products()
    entries = 1 + v.rates + len(bumps[0])
    for b, vegas in enumerate(v.analytic_vegas(model, v.setup.forwards)):
        for i in range(products):
            index = i * entries + v.rates + 1 + b
            deviation = _standard_errors(values[index] - vegas[i], errors[index])
            if deviation > 4.5:
                wrong.append(f"caplet {i}, bump {b}: {values[index]} instead of {vegas[i]}, {deviation} s.e.")

    # The evolver goes on with the paths after those of the first engine; a copy of it in C++ starts with them.
    evolver = LogNormalFwdRateEuler(model, MTBrownianGeneratorFactory(_SEED), v.numeraires)
    stats = SequenceStatisticsInc(products * (v.rates + 1))
    PathwiseAccountingEngine(evolver, product, model, initial_value).multiple_path_values(stats, _PATHS)
    means, standard_errors = stats.mean(), stats.error_estimate()
    for i in range(products):
        pairs = [(i, i * entries)]
        pairs.extend(((i + 1) * products + j, i * entries + 1 + j) for j in range(v.rates))
        for j, (index, vegas_index) in enumerate(pairs):
            if abs(means[index] - values[vegas_index]) > 5 * standard_errors[index]:
                name = "price" if j == 0 else f"delta {j - 1}"
                wrong.append(f"caplet {i}, {name}: {values[vegas_index]}, and {means[index]} without vegas")
    return wrong


def _wrong_cap_vegas(v: _PathwiseVegas) -> list[str]:
    """The vegas of caps from the two engines and from Black's formula."""
    s = v.setup
    strike = s.forwards[0]
    ranges = [(i + 2, i + 3) for i in range(0, v.rates - 2, 3)]
    caps = MarketModelPathwiseMultiDeflatedCap(s.rate_times, s.accruals, s.payment_times, strike, ranges)
    model = v.model(1)
    bumps = v.vega_bumps(1)

    def run(engine: type[PathwiseVegasAccountingEngine | PathwiseVegasOuterAccountingEngine]) -> list[list[float]]:
        evolver = LogNormalFwdRateEuler(model, MTBrownianGeneratorFactory(_SEED), v.numeraires)
        values: list[float] = []
        errors: list[float] = []
        engine(evolver, caps, model, bumps, s.discounts[evolver.numeraires()[0]]).multiple_path_values(
            values, errors, _PATHS
        )
        return [values, errors]

    values, errors = run(PathwiseVegasAccountingEngine)
    outer_values, _ = run(PathwiseVegasOuterAccountingEngine)
    wrong = [
        f"result {i}: {x}, and {y} from the outer engine"
        for i, (x, y) in enumerate(zip(values, outer_values, strict=True))
        if not abs(x - y) <= 1e-8
    ]
    entries = 1 + v.rates + len(bumps[0])
    for b, vegas in enumerate(v.analytic_vegas(model, [strike] * v.rates)):
        for i, (start, end) in enumerate(ranges):
            index = i * entries + v.rates + 1 + b
            vega = total(vegas[start:end])
            deviation = _standard_errors(values[index] - vega, errors[index])
            if deviation > 4.0:
                wrong.append(f"cap {i}, bump {b}: {values[index]} instead of {vega}, {deviation} s.e.")
    return wrong


@pytest.mark.slow
@pytest.mark.parametrize(
    "check",
    [
        _wrong_swaption_pseudo_derivatives,
        _wrong_cap_price_derivatives,
        _wrong_cap_volatility_derivatives,
        _wrong_rate_jacobians,
        _wrong_caplet_vegas,
        _wrong_deflated_caplet_vegas,
        _wrong_cap_vegas,
    ],
    ids=[
        "swaption volatilities",
        "cap prices",
        "cap volatilities",
        "rates",
        "caplets",
        "deflated caplets",
        "caps",
    ],
)
def test_pathwise_vegas(check: Callable[[_PathwiseVegas], list[str]]) -> None:
    """The parts of the case of C++ are parameters."""
    wrong = check(_PathwiseVegas())
    assert not wrong, "\n".join(wrong)


class _MarketVegas:
    """The setup of ``testPathwiseMarketVegas``."""

    def __init__(self) -> None:
        s = _Setup()
        self.setup = s
        self.state = LMMCurveState(s.rate_times)
        self.state.set_on_forward_rates(s.forwards)
        self.swap_rates = list(self.state.coterminal_swap_rates())
        dummy = MultiStepOptionlets(
            s.rate_times, s.accruals, s.payment_times, [_call(rate) for rate in self.swap_rates]
        )
        self.evolution = dummy.evolution()
        self.rates = self.evolution.number_of_rates()
        self.steps = self.evolution.number_of_steps()
        self.swaptions_deflated = MarketModelPathwiseCoterminalSwaptionsDeflated(s.rate_times, self.swap_rates)
        self.caps = [Cap(i, i + 3, s.forwards[0]) for i in range(0, self.rates - 2, 3)]
        self.caps_deflated = MarketModelPathwiseMultiDeflatedCap(
            s.rate_times,
            s.accruals,
            s.payment_times,
            s.forwards[0],
            [(cap.start_index, cap.end_index) for cap in self.caps],
        )
        self.swaptions = [Swaption(i, self.rates) for i in range(self.rates)]

    def model(self, factors: int) -> MarketModel:
        return self.setup.market_model(True, self.evolution, factors, _ModelType.AbcdVol)

    def bumps(self, model: MarketModel) -> list[list[Matrix]]:
        """By step and instrument the changes of the pseudo-roots that move its implied volatility by one percent."""
        # The multiplier is how much the length of a vector may grow, the tolerance the least length of a projection.
        finder = OrthogonalizedBumpFinder(VegaBumpCollection(model, True), self.swaptions, self.caps, 50, 1e-6)
        return finder.get_vega_bumps()

    def simulated_vegas(
        self, model: MarketModel, product: MarketModelPathwiseMultiProduct
    ) -> tuple[list[list[float]], list[list[float]], float]:
        """By product the vegas and their standard errors, and the initial value of the numeraire."""
        bumps = self.bumps(model)
        evolver = LogNormalFwdRateEuler(model, MTBrownianGeneratorFactory(_SEED), product.suggested_numeraires())
        initial_value = self.setup.discounts[evolver.numeraires()[0]]
        values: list[float] = []
        errors: list[float] = []
        PathwiseVegasAccountingEngine(evolver, product, model, bumps, initial_value).multiple_path_values(
            values, errors, _PATHS
        )
        entries = 1 + self.rates + len(bumps[0])
        rows = [slice(i * entries + self.rates + 1, (i + 1) * entries) for i in range(product.number_of_products())]
        return [values[r] for r in rows], [errors[r] for r in rows], initial_value


def _wrong_vegas(
    vegas: list[list[float]], errors: list[list[float]], expected: list[float], first: int
) -> list[str]:
    """Each instrument has a vega only with respect to itself, whose bump has the index ``first`` more."""
    wrong: list[str] = []
    for i, (row, row_errors) in enumerate(zip(vegas, errors, strict=True)):
        for j, (vega, error) in enumerate(zip(row, row_errors, strict=True)):
            is_diagonal = j == i + first
            model_vega = expected[i] if is_diagonal else 0.0
            # It is silly to penalize for a tiny standard error.
            deviation = (vega - model_vega) / (error + 1e-6)
            if not abs(deviation) <= (4 if is_diagonal else 3.5):
                wrong.append(f"instrument {i}, bump {j}: {vega} instead of {model_vega}, {deviation} s.e.")
    return wrong


def _wrong_analytic_market_vegas(m: _MarketVegas) -> list[str]:
    """The bumps times the derivatives of the implied volatilities are one percent and zero."""
    model = m.model(1)
    bumps = m.bumps(model)
    derivatives: list[SwaptionPseudoDerivative | CapPseudoDerivative] = [
        SwaptionPseudoDerivative(model, swaption.start_index, swaption.end_index) for swaption in m.swaptions
    ]
    derivatives.extend(
        CapPseudoDerivative(model, cap.strike, cap.start_index, cap.end_index, 0.95) for cap in m.caps
    )
    wrong: list[str] = []
    for i, derivative in enumerate(derivatives):
        for j in range(len(bumps[0])):
            vega = 0.0
            for k in range(m.steps):
                products = bumps[k][j] * derivative.volatility_derivative(k)
                for x in products.ravel().tolist():
                    vega += x
            expected = 0.01 if i == j else 0.0
            if not abs(vega - expected) <= 1e-8:
                wrong.append(f"instrument {i}, bump {j}: {vega} instead of {expected}")
    return wrong


def _wrong_numerical_swaptions(m: _MarketVegas) -> list[str]:
    """The analytic derivatives of the cash flows of the swaptions against numerical ones, path by path."""
    s = m.setup
    model = m.model(1)
    products = (
        m.swaptions_deflated,
        MarketModelPathwiseCoterminalSwaptionsNumericalDeflated(s.rate_times, m.swap_rates, 1e-6),
    )
    number = m.swaptions_deflated.number_of_products()
    flows_of_product = m.swaptions_deflated.max_number_of_cash_flows_per_product_per_step()
    numbers = [[0] * number for _ in products]
    cash_flows = [
        [
            [PathwiseCashFlow(0, [0.0] * (m.rates + 1)) for _ in range(flows_of_product)]
            for _ in range(number)
        ]
        for _ in products
    ]
    factory = MTBrownianGeneratorFactory(_SEED)
    evolvers = [
        LogNormalFwdRateEuler(model, factory, m.swaptions_deflated.suggested_numeraires()) for _ in products
    ]
    wrong: list[str] = []
    for path in range(10):
        for evolver, product in zip(evolvers, products, strict=True):
            evolver.start_new_path()
            product.reset()
        done = False
        step = 0
        while not done:
            both_done: list[bool] = []
            for i, (evolver, product) in enumerate(zip(evolvers, products, strict=True)):
                evolver.advance_step()
                both_done.append(product.next_time_step(evolver.current_state(), numbers[i], cash_flows[i]))
            done = both_done[0]
            assert both_done[0] == both_done[1]
            assert numbers[0] == numbers[1]
            for i, count in enumerate(numbers[0]):
                for k in range(count):
                    amounts = zip(cash_flows[0][i][k].amount, cash_flows[1][i][k].amount, strict=True)
                    wrong.extend(
                        f"path {path}, step {step}, swaption {i}, amount {j}: {x}, and numerically {y}"
                        for j, (x, y) in enumerate(amounts)
                        if not abs(x - y) <= 1e-6
                    )
            step += 1
    return wrong


def _wrong_swaption_market_vegas(m: _MarketVegas) -> list[str]:
    """The vegas of the swaptions with respect to themselves, to each other and to the caps."""
    model = m.model(1)
    vegas, errors, initial_value = m.simulated_vegas(model, m.swaptions_deflated)
    expected: list[float] = []
    for i, swaption in enumerate(m.swaptions):
        volatility = SwapForwardMappings.swaption_implied_volatility(model, swaption.start_index, swaption.end_index)
        rate = m.swap_rates[i]
        annuity = m.state.coterminal_swap_annuity(0, i) * initial_value
        expiry = m.setup.rate_times[i]
        vega = black_formula_vol_derivative(rate, rate, volatility * ieee.sqrt(expiry), expiry, annuity, 0.0)
        expected.append(vega * 0.01)  # one percent move
    return _wrong_vegas(vegas, errors, expected, 0)


def _wrong_cap_market_vegas(m: _MarketVegas) -> list[str]:
    """The vegas of the caps with respect to themselves, to each other and to the swaptions."""
    s = m.setup
    model = m.model(2)
    vegas, errors, initial_value = m.simulated_vegas(model, m.caps_deflated)
    expected: list[float] = []
    for cap in m.caps:
        derivative = CapPseudoDerivative(model, cap.strike, cap.start_index, cap.end_index, initial_value)
        volatility = derivative.implied_volatility()
        vega = 0.0
        for j in range(cap.start_index, cap.end_index):
            annuity = m.state.discount_ratio(j + 1, 0) * initial_value * s.accruals[j]
            expiry = s.rate_times[j]
            std_dev = volatility * ieee.sqrt(expiry)
            vega += black_formula_vol_derivative(cap.strike, s.forwards[j], std_dev, expiry, annuity, 0.0)
        expected.append(vega * 0.01)  # one percent move
    return _wrong_vegas(vegas, errors, expected, len(m.swaptions))


@pytest.mark.slow
@pytest.mark.parametrize(
    "check",
    [
        _wrong_analytic_market_vegas,
        _wrong_numerical_swaptions,
        _wrong_swaption_market_vegas,
        _wrong_cap_market_vegas,
    ],
    ids=["analytic", "numerical swaptions", "swaptions", "caps"],
)
def test_pathwise_market_vegas(check: Callable[[_MarketVegas], list[str]]) -> None:
    """The parts of the case of C++ are parameters."""
    wrong = check(_MarketVegas())
    assert not wrong, "\n".join(wrong)


def test_abcd_volatility_integration() -> None:
    a, b, c, d = -0.0597, 0.1677, 0.5403, 0.1710
    n = 10
    precision = 1e-04
    function = AbcdFunction(a, b, c, d)
    integral = SegmentIntegral(20000)
    wrong: list[str] = []
    for i in range(n):
        t1 = 0.5 * (1 + i)  # expiry of forward 1: after it the volatility is 0
        for k in range(n - i):
            t2 = 0.5 * (1 + k)  # expiry of forward 2: after it the volatility is 0
            square = AbcdSquared(a, b, c, d, t1, t2)
            for j in range(n):
                x_min = 0.5 * j
                for m in range(n - j):
                    x_max = x_min + 0.5 * m
                    numerical = integral(square, x_min, x_max)
                    analytical = function.covariance(x_min, x_max, t1, t2)
                    where = f"T1={t1}, T2={t2}, from {x_min} to {x_max}"
                    if not abs(analytical - numerical) <= precision:
                        wrong.append(f"{where}: {analytical}, and numerically {numerical}")
                    if t1 == t2:
                        variance = function.variance(x_min, x_max, t1)
                        if not abs(analytical - variance) <= 1e-14:
                            wrong.append(f"{where}: covariance {analytical} and variance {variance}")
    assert not wrong, "\n".join(wrong)


def test_abcd_volatility_compare() -> None:
    """The two implementations agree up to the earlier of the two rate times."""
    s = _Setup()
    # The parameters of Rebonato; the ones of Brigo and Mercurio are b, c, d, a.
    a, b, c, d = 0.0597, 0.1677, 0.5403, 0.1710
    model = LmExtLinearExponentialVolModel(s.rate_times, b, c, d, a)
    abcd = AbcdFunction(a, b, c, d)
    wrong: list[str] = []
    for i1, t1 in enumerate(s.rate_times):
        for i2, t2 in enumerate(s.rate_times):
            t = 0.0
            while True:
                model_covariance = model.integrated_variance(i1, i2, t)
                abcd_covariance = abcd.covariance(0, t, t1, t2)
                if not abs(model_covariance - abcd_covariance) <= 1e-10:
                    wrong.append(f"T1={t1}, T2={t2}, up to {t}: {abcd_covariance} and {model_covariance}")
                t += 0.5
                if t >= min(t1, t2):
                    break
    assert not wrong, "\n".join(wrong)


def test_abcd_volatility_fit() -> None:
    s = _Setup()
    times = s.rate_times[:-1]
    calibration = AbcdCalibration(times, s.black_vols)
    error_before = calibration.error()
    calibration.compute()
    error = calibration.error()
    parameters = (calibration.a(), calibration.b(), calibration.c(), calibration.d())
    assert error < error_before, f"{error_before} before and {error} after the fit with {parameters}"

    abcd = AbcdFunction(*parameters)
    tolerance = 3.0e-4
    wrong = [
        f"fixing time {t}: market volatility {vol}, model volatility {abcd.volatility(0.0, t, t)}, k {k}"
        for t, vol, k in zip(times, s.black_vols, calibration.k(times, s.black_vols), strict=True)
        if not abs(k - 1.0) <= tolerance
    ]
    assert not wrong, "\n".join([str(calibration.end_criteria()), *wrong])


@pytest.mark.slow
@pytest.mark.parametrize("measure", [_Measure.MoneyMarket, _Measure.Terminal], ids=lambda m: m.value)
@pytest.mark.parametrize("factors", [1, 2, _ALL_FACTORS])
def test_stoch_vol_forwards_and_optionlets(factors: int, measure: _Measure) -> None:
    s = _Setup()
    n = len(s.accruals)
    forward_strikes = [forward + 0.01 for forward in s.forwards]
    product = MultiProductComposite()
    product.add(MultiStepForwards(s.rate_times, s.accruals, s.payment_times, forward_strikes))
    product.add(MultiStepOptionlets(s.rate_times, s.accruals, s.payment_times, [_call(f) for f in s.forwards]))
    product.finalize()
    evolution = product.evolution()

    mean_level, reversion_speed, vol_var, v0 = 1.0, 1.0, 1.0, 1.0
    vol_process = SquareRootAndersen(
        mean_level, reversion_speed, vol_var, v0, evolution.evolution_times(), 8, 0.5, 0.5, 1.5
    )
    numeraires = _make_measure(product, measure)
    model = s.market_model(True, evolution, factors, _ModelType.FlatVol)
    evolver = SVDDFwdRatePc(model, MTBrownianGeneratorFactory(_SEED), vol_process, 2, 2, numeraires)
    stats = s.simulate(evolver, product)
    results, errors = stats.mean(), stats.error_estimate()

    wrong: list[str] = []
    for i in range(n):
        expected = s.discounts[i] - s.discounts[i + 1] * (1 + forward_strikes[i] * s.accruals[i])
        deviation = (results[i] - expected) / errors[i]
        if not abs(deviation) <= 3.5:
            wrong.append(f"forward {i}: {results[i]} instead of {expected}, {deviation} standard errors")

    curve = flat_rate(0.0, SimpleDayCounter())
    for i in range(n):
        coefficient = s.volatilities[i]
        process = HestonProcess(
            risk_free_rate=curve,
            dividend_yield=curve,
            s0=SimpleQuote(s.forwards[i] + _DISPLACEMENT),
            v0=v0 * coefficient * coefficient,
            kappa=reversion_speed,
            theta=coefficient * coefficient * mean_level,
            sigma=coefficient * vol_var,
            rho=0.0,
        )
        engine = AnalyticHestonEngine.with_integration(
            HestonModel(process), ComplexLogFormula.Gatheral, Integration.gauss_laguerre(128)
        )
        expected = engine.price_vanilla_payoff(
            payoff=_call(s.forwards[i] + _DISPLACEMENT), maturity=s.rate_times[i]
        )
        expected *= s.accruals[i] * s.discounts[i + 1]
        # The standard error is that of the forward, as in C++.
        deviation = (results[i + n] - expected) / errors[i]
        if not abs(deviation) <= 4:
            wrong.append(f"caplet {i}: {results[i + n]} instead of {expected}, {deviation} standard errors")
    assert not wrong, "\n".join(wrong)


def test_drift_calculator() -> None:
    """With all factors the calculation with and without the reduction of factors gives the same drifts."""
    s = _Setup()
    tolerance = 1.0e-16
    factors = len(s.forwards)
    evolution = EvolutionDescription(s.rate_times, s.rate_times[:-1])
    numeraires = money_market_plus_measure(evolution, _MEASURE_OFFSET)
    alive = evolution.first_alive_rate()
    steps = evolution.number_of_steps()
    drifts = [0.0] * steps
    reduced = [0.0] * steps
    wrong: list[str] = []
    for model_type in _ModelType:
        model = s.market_model(True, evolution, factors, model_type)
        for j in range(steps):
            for h in range(alive[j], len(numeraires)):
                calculator = LMMDriftCalculator(
                    model.pseudo_root(j), model.displacements(), evolution.rate_taus(), numeraires[h], alive[j]
                )
                calculator.compute_plain(s.forwards, drifts)
                calculator.compute_reduced(s.forwards, reduced)
                wrong.extend(
                    f"{model_type.value}, step {j + 1}, numeraire {h + 1}, drift {i + 1}: {x} and {y} reduced"
                    for i, (x, y) in enumerate(zip(drifts, reduced, strict=True))
                    if not abs(y - x) <= tolerance
                )
    assert not wrong, "\n".join(wrong)


def test_is_in_subset() -> None:
    """C++ only runs it, as a test of its speed."""
    size = 100
    times = [i * 1.0 for i in range(size)]
    subset = [size + i * 1.0 for i in range(size)]
    assert is_in_subset(times, subset) == [False] * size


def test_abcd_degenerate_cases() -> None:
    for function in (AbcdFunction(0.0, 0.0, 1.0e-15, 1.0), AbcdFunction(1.0, 0.0, 1.0e-50, 0.0)):
        covariance = function.covariance(0.0, 1.0, 1.0, 1.0)
        assert math.isfinite(covariance)
        assert abs(covariance - 1.0) <= 1e-14


def test_covariance() -> None:
    """With volatilities of 1 the covariance of a step is the correlation times its length."""
    n = 10
    rate_times = [float(i) for i in range(1, n + 1)]
    evolution_times = {
        "one evolution time": [float(n - 1)],
        "evolution times on rate fixings": [float(i) for i in range(1, n)],
        "evolution times on rate fixings and midpoints between fixings": [0.5 * i for i in range(1, 2 * n - 1)],
        "irregular evolution times": [0.3, 1.3, 2.0, 4.5, 8.2],
    }
    ones = [1.0] * (n - 1)
    zeros = [0.0] * (n - 1)
    c = exponential_forward_correlation(rate_times, 0.5, 0.2, 1.0, 0.0)
    correlation = TimeHomogeneousForwardCorrelation(c, rate_times)
    wrong: list[str] = []
    for name, times in evolution_times.items():
        evolution = EvolutionDescription(rate_times, times)
        models: list[MarketModel] = [
            FlatVol(ones, correlation, evolution, n - 1, zeros, zeros),
            AbcdVol(1.0, 0.0, 1.0e-50, 0.0, ones, correlation, evolution, n - 1, zeros, zeros),
        ]
        for model in models:
            for i, time in enumerate(times):
                covariance = model.covariance(i)
                dt = time - (times[i - 1] if i > 0 else 0.0)
                wrong.extend(
                    f"{type(model).__name__}, {name}, step {i} at ({x}, {y}): "
                    f"{covariance[x, y]} instead of {c[x, y] * dt}"
                    for x in range(n - 1)
                    for y in range(n - 1)
                    if min(rate_times[x], rate_times[y]) >= time
                    and not abs(float(covariance[x, y]) - float(c[x, y]) * dt) <= 1.0e-14
                )
    assert not wrong, "\n".join(wrong)
