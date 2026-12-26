"""The log-normal market model of constant maturity swap rates: exact prices of swaps and swaptions.

# C++ parity: test-suite/marketmodel_cms.cpp (v1.44.1).
"""

from __future__ import annotations

from enum import Enum

import pytest

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.math import ieee
from pquantlib.math.statistics.sequence_statistics import SequenceStatisticsInc
from pquantlib.models.marketmodels.accounting_engine import AccountingEngine
from pquantlib.models.marketmodels.browniangenerators.sobol_brownian_generator import (
    SobolBrownianGenerator,
    SobolBrownianGeneratorFactory,
)
from pquantlib.models.marketmodels.correlations.exp_correlations import exponential_forward_correlation
from pquantlib.models.marketmodels.correlations.time_homogeneous_forward_correlation import (
    TimeHomogeneousForwardCorrelation,
)
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.evolution_description import (
    EvolutionDescription,
    check_compatibility,
    is_in_money_market_measure,
    is_in_terminal_measure,
    money_market_measure,
    terminal_measure,
)
from pquantlib.models.marketmodels.evolver import MarketModelEvolver
from pquantlib.models.marketmodels.evolvers.lognormal_cmswap_rate_pc import LogNormalCmSwapRatePc
from pquantlib.models.marketmodels.market_model import MarketModel
from pquantlib.models.marketmodels.models.abcd_vol import AbcdVol
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.multi_product import MarketModelMultiProduct
from pquantlib.models.marketmodels.products.multiproduct_composite import MultiProductComposite
from pquantlib.models.marketmodels.products.multistep_coterminal_swaps import MultiStepCoterminalSwaps
from pquantlib.models.marketmodels.products.multistep_coterminal_swaptions import MultiStepCoterminalSwaptions
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_MARKET_VOLS = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649,
    0.24066384, 0.24023111, 0.23900189, 0.23726699, 0.23522952, 0.23303022, 0.23076564,
    0.22850101, 0.22627951, 0.22412881, 0.22206569, 0.22009939,
]  # fmt: skip

_LONG_TERM_CORRELATION = 0.5
_BETA = 0.2
_DISPLACEMENT = 0.02
_SEED = 42
_PATHS = 32767


class _ModelType(Enum):
    FlatVol = "flat volatility"
    AbcdVol = "abcd volatility"


class _Setup:
    """``setup()``, whose results are global variables in C++."""

    def __init__(self) -> None:
        today = ObservableSettings().evaluation_date_or_today()
        dates = Schedule.from_rule(
            today,
            today + Period(10, TimeUnit.Years),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        day_counter = SimpleDayCounter()
        self.rate_times = [day_counter.year_fraction(today, dates[i]) for i in range(1, len(dates))]
        self.rates = len(self.rate_times) - 1
        self.accruals = [self.rate_times[i + 1] - self.rate_times[i] for i in range(self.rates)]
        forwards = [0.03 + 0.0010 * i for i in range(self.rates)]
        state = LMMCurveState(self.rate_times)
        state.set_on_forward_rates(forwards)
        # As many rates are spanned as there are.
        self.swap_rates = list(state.cm_swap_rates(self.rates))
        self.annuities = [state.cm_swap_annuity(i, i, self.rates) for i in range(self.rates)]
        self.discounts = [0.95]
        for forward, accrual in zip(forwards, self.accruals, strict=True):
            self.discounts.append(self.discounts[-1] / (1.0 + forward * accrual))
        self.volatilities = [
            rate * vol / (rate + _DISPLACEMENT) for rate, vol in zip(self.swap_rates, _MARKET_VOLS, strict=True)
        ]

    def market_model(self, evolution: EvolutionDescription, factors: int, model: _ModelType) -> MarketModel:
        correlations = TimeHomogeneousForwardCorrelation(
            exponential_forward_correlation(evolution.rate_times(), _LONG_TERM_CORRELATION, _BETA),
            evolution.rate_times(),
        )
        rates = self.swap_rates
        displacements = [_DISPLACEMENT] * len(rates)
        if model is _ModelType.FlatVol:
            return FlatVol(self.volatilities, correlations, evolution, factors, rates, displacements)
        return AbcdVol(
            0.0, 0.0, 1.0, 1.0, self.volatilities, correlations, evolution, factors, rates, displacements
        )

    def simulate(self, evolver: MarketModelEvolver, product: MarketModelMultiProduct) -> SequenceStatisticsInc:
        engine = AccountingEngine(evolver, product, self.discounts[evolver.numeraires()[0]])
        stats = SequenceStatisticsInc(product.number_of_products())
        engine.multiple_path_values(stats, _PATHS)
        return stats

    def wrong_results(self, stats: SequenceStatisticsInc, fixed_rate: float) -> list[str]:
        """The swaps come first and then the swaptions."""
        results, errors = stats.mean(), stats.error_estimate()
        wrong: list[str] = []
        for i in range(self.rates):
            annuity = self.annuities[i] * self.discounts[i]
            expected = annuity * (self.swap_rates[i] - fixed_rate)
            deviation = (results[i] - expected) / errors[i]
            if not abs(deviation) <= 0.5:
                wrong.append(f"swap {i}: {results[i]} instead of {expected}, {deviation} standard errors")

            expected = BlackCalculator(
                PlainVanillaPayoff(OptionType.Call, fixed_rate + _DISPLACEMENT),
                self.swap_rates[i] + _DISPLACEMENT,
                self.volatilities[i] * ieee.sqrt(self.rate_times[i]),
                annuity,
            ).value()
            k = self.rates + i
            deviation = (results[k] - expected) / errors[k]
            if not abs(deviation) <= 2.0:
                wrong.append(f"swaption {i}: {results[k]} instead of {expected}, {deviation} standard errors")
        return wrong


@pytest.mark.parametrize("model", list(_ModelType), ids=lambda model: model.value)
def test_multi_step_cm_swaps_and_swaptions(model: _ModelType) -> None:
    s = _Setup()
    fixed_rate = 0.04
    payoffs = [PlainVanillaPayoff(OptionType.Call, fixed_rate)] * s.rates
    product = MultiProductComposite()
    # With so many spanned rates each constant maturity swap ends with the last rate like a coterminal one.
    product.add(MultiStepCoterminalSwaps(s.rate_times, s.accruals, s.accruals, s.rate_times[1:], fixed_rate))
    product.add(MultiStepCoterminalSwaptions(s.rate_times, s.rate_times[:-1], payoffs))
    product.finalize()
    evolution = product.evolution()

    # C++ sets the money market measure up too, but has no evolver for it.
    numeraires = money_market_measure(evolution)
    assert is_in_money_market_measure(evolution, numeraires)
    assert not is_in_terminal_measure(evolution, numeraires)
    check_compatibility(evolution, numeraires)

    numeraires = terminal_measure(evolution)
    assert is_in_terminal_measure(evolution, numeraires)
    check_compatibility(evolution, numeraires)
    factory = SobolBrownianGeneratorFactory(SobolBrownianGenerator.Ordering.DIAGONAL, _SEED)
    evolver = LogNormalCmSwapRatePc(s.rates, s.market_model(evolution, s.rates, model), factory, numeraires)
    wrong = s.wrong_results(s.simulate(evolver, product), fixed_rate)
    assert not wrong, "\n".join(wrong)
