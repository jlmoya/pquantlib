"""The derivatives of swap rates to forward rates, and the volatility of a swaption that they give.

# C++ parity: test-suite/swapforwardmappings.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.math import ieee
from pquantlib.math.matrix import Matrix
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
from pquantlib.models.marketmodels.evolver import MarketModelEvolver
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_pc import LogNormalFwdRatePc
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.multi_product import MarketModelMultiProduct
from pquantlib.models.marketmodels.products.multistep_swaption import MultiStepSwaption
from pquantlib.models.marketmodels.swap_forward_mappings import SwapForwardMappings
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
_PATHS = 32767


class _MarketModelData:
    def __init__(self) -> None:
        today = ObservableSettings().evaluation_date_or_today()
        dates = Schedule.from_rule(
            today,
            today + Period(9, TimeUnit.Years),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        self.nb_rates = len(dates) - 2
        day_counter = SimpleDayCounter()
        self.rate_times = [day_counter.year_fraction(today, dates[i]) for i in range(1, self.nb_rates + 2)]
        self.displacements = [0.0] * self.nb_rates
        self.forwards = [0.03 + 0.0010 * i for i in range(self.nb_rates)]
        self.discount_factors = [1.0]
        for i, forward in enumerate(self.forwards):
            accrual = self.rate_times[i + 1] - self.rate_times[i]
            self.discount_factors.append(self.discount_factors[-1] / (1 + forward * accrual))
        self.volatilities = _MARKET_VOLS[: self.nb_rates]


def _simulate(
    todays_discounts: list[float], evolver: MarketModelEvolver, product: MarketModelMultiProduct
) -> SequenceStatisticsInc:
    initial_numeraire_value = todays_discounts[evolver.numeraires()[0]]
    engine = AccountingEngine(evolver, product, initial_numeraire_value)
    stats = SequenceStatisticsInc(product.number_of_products())
    engine.multiple_path_values(stats, _PATHS)
    return stats


def _jacobian_errors(
    name: str,
    data: _MarketModelData,
    rate: Callable[[LMMCurveState, int], float],
    formula: Callable[[LMMCurveState], Matrix],
) -> list[str]:
    """Where the formula differs from the change of the rates when one forward rate is bumped."""
    n = data.nb_rates
    bump = 1e-8
    tolerance = 1e-5
    state = LMMCurveState(data.rate_times)
    bumped: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(n):
            forwards = list(data.forwards)
            forwards[j] += bump
            state.set_on_forward_rates(forwards)
            up = rate(state, i)
            forwards[j] -= 2.0 * bump
            state.set_on_forward_rates(forwards)
            down = rate(state, i)
            bumped[i, j] = (up - down) / (2.0 * bump)
    model = formula(state)
    return [
        f"{name}, rate {i}, sensitivity {j}: formula {float(model[i, j])}, bumping {bumped[i, j]}"
        for i in range(n)
        for j in range(n)
        if not abs(float(model[i, j]) - bumped[i, j]) <= tolerance
    ]


def test_forward_swap_jacobians() -> None:
    data = _MarketModelData()
    wrong = _jacobian_errors(
        "coinitial swaps",
        data,
        lambda state, i: state.cm_swap_rate(0, i + 1),
        SwapForwardMappings.coinitial_swap_forward_jacobian,
    )
    for spanning in range(1, data.nb_rates):
        wrong += _jacobian_errors(
            f"swaps of {spanning} rates",
            data,
            lambda state, i, spanning=spanning: state.cm_swap_rate(i, spanning),
            lambda state, spanning=spanning: SwapForwardMappings.cm_swap_forward_jacobian(state, spanning),
        )
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("start_index", [1, 6, 11])
def test_swaption_implied_volatility(start_index: int) -> None:
    data = _MarketModelData()
    n = data.nb_rates
    assert start_index in range(1, n - 2, 5)
    state = LMMCurveState(data.rate_times)
    state.set_on_forward_rates(data.forwards)
    strike = 0.03
    end_index = n - 2
    product = MultiStepSwaption(
        data.rate_times, start_index, end_index, PlainVanillaPayoff(OptionType.Call, strike)
    )
    evolution = product.evolution()
    displacement = data.displacements[0]

    correlations = exponential_forward_correlation(evolution.rate_times(), 0.5, 0.2)
    model = FlatVol(
        data.volatilities,
        TimeHomogeneousForwardCorrelation(correlations, data.rate_times),
        evolution,
        n,
        state.forward_rates(),
        data.displacements,
    )
    evolver = LogNormalFwdRatePc(
        model, SobolBrownianGeneratorFactory(SobolBrownianGenerator.Ordering.DIAGONAL), [n] * n
    )
    stats = _simulate(data.discount_factors, evolver, product)

    implied_volatility = SwapForwardMappings.swaption_implied_volatility(model, start_index, end_index)
    spanning = end_index - start_index
    swap_rate = state.cm_swap_rate(start_index, spanning)
    annuity = state.cm_swap_annuity(start_index, start_index, spanning) * data.discount_factors[start_index]
    expected = BlackCalculator(
        PlainVanillaPayoff(OptionType.Call, strike + displacement),
        swap_rate + displacement,
        implied_volatility * ieee.sqrt(data.rate_times[start_index]),
        annuity,
    ).value()
    error = (expected - stats.mean()[0]) / stats.error_estimate()[0]
    assert abs(error) <= 3.5, f"expected {expected}, simulated {stats.mean()[0]}: {error} standard errors"

