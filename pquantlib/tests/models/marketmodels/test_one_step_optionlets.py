"""Simulated one-step forwards and optionlets for each evolver, model and measure, against C++.

# C++ parity: testOneStepForwardsAndOptionlets and testOneStepNormalForwardsAndOptionlets in
# test-suite/marketmodel.cpp (v1.43), with 1023 paths.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.math.statistics.sequence_statistics import SequenceStatisticsInc
from pquantlib.models.marketmodels.accounting_engine import AccountingEngine
from pquantlib.models.marketmodels.browniangenerators.mt_brownian_generator import MTBrownianGeneratorFactory
from pquantlib.models.marketmodels.correlations.exp_correlations import exponential_correlations
from pquantlib.models.marketmodels.correlations.time_homogeneous_forward_correlation import (
    TimeHomogeneousForwardCorrelation,
)
from pquantlib.models.marketmodels.evolution_description import money_market_measure, terminal_measure
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_balland import LogNormalFwdRateBalland
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_ipc import LogNormalFwdRateIpc
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_pc import LogNormalFwdRatePc
from pquantlib.models.marketmodels.evolvers.normal_fwd_rate_pc import NormalFwdRatePc
from pquantlib.models.marketmodels.models.abcd_vol import AbcdVol
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.products.multiproduct_composite import MultiProductComposite
from pquantlib.models.marketmodels.products.onestep_forwards import OneStepForwards
from pquantlib.models.marketmodels.products.onestep_optionlets import OneStepOptionlets
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES = load("java/models/marketmodels/one/step/optionlets")["cases"]
_VOLS = [
    0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717, 0.23731450, 0.23988649, 0.24066384, 0.24023111,
]
_EVOLVERS = {
    "Pc": LogNormalFwdRatePc,
    "Balland": LogNormalFwdRateBalland,
    "Ipc": LogNormalFwdRateIpc,
    "NormalPc": NormalFwdRatePc,
}


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_against_cpp(case: dict[str, Any]) -> None:
    p, expected = case["inputs"], case["expected"]
    today = Date.from_ymd(15, Month.January, 2026)
    dates = Schedule.from_rule(
        today,
        today + Period(5, TimeUnit.Years),
        Period(6, TimeUnit.Months),
        NullCalendar(),
        BusinessDayConvention.Following,
        BusinessDayConvention.Following,
        DateGeneration.Backward,
        False,
    ).dates
    times = [SimpleDayCounter().year_fraction(today, d) for d in dates[1:]]
    n = len(times) - 1
    accruals = [times[i + 1] - times[i] for i in range(n)]
    forwards = [0.03 + 0.0010 * i for i in range(n)]
    discounts = [0.95]
    for f, accrual in zip(forwards, accruals, strict=True):
        discounts.append(discounts[-1] / (1.0 + f * accrual))

    product = MultiProductComposite()
    product.add(OneStepForwards(times, accruals, times[1:], [f + 0.01 for f in forwards]))
    product.add(OneStepOptionlets(times, accruals, times[1:], [PlainVanillaPayoff(OptionType.Call, f) for f in forwards]))
    product.finalize()
    evolution = product.evolution()
    correlation = TimeHomogeneousForwardCorrelation(
        exponential_correlations(evolution.rate_times(), 0.5, 0.2), evolution.rate_times()
    )
    numeraires = terminal_measure(evolution) if p["measure"] == "Terminal" else money_market_measure(evolution)
    vols = [v * f for v, f in zip(_VOLS, forwards, strict=True)] if p["evolver"] == "NormalPc" else _VOLS
    if p["model"] == "Flat":
        model = FlatVol(vols, correlation, evolution, n, forwards, [0.0] * n)
    else:
        model = AbcdVol(0.0, 0.0, 1.0, 1.0, vols, correlation, evolution, n, forwards, [0.0] * n)
    evolver = _EVOLVERS[p["evolver"]](model, MTBrownianGeneratorFactory(42), numeraires)
    engine = AccountingEngine(evolver, product, discounts[evolver.numeraires()[0]])
    statistics = SequenceStatisticsInc(product.number_of_products())
    engine.multiple_path_values(statistics, p["paths"])
    for i, (actual, value) in enumerate(zip(statistics.mean(), expected["means"], strict=True)):
        tight(actual, value, reason=f"mean {i}")
    for i, (actual, value) in enumerate(zip(statistics.error_estimate(), expected["error_estimates"], strict=True)):
        tight(actual, value, reason=f"error estimate {i}")
