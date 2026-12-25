"""Differences between the volatilities of two market models.

# C++ parity: ql/models/marketmodels/marketmodeldifferences.{hpp,cpp} (v1.43).

A negative difference of variances gives NaN. The header of C++ declares a
``coterminalSwapPseudoRoots`` with three arguments that has no body; the function
here is the one that the source file defines.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pquantlib.math.matrix import Matrix
    from pquantlib.models.marketmodels.market_model import MarketModel
    from pquantlib.models.marketmodels.models.piecewise_constant_variance import PiecewiseConstantVariance
    from pquantlib.models.marketmodels.piecewise_constant_correlation import PiecewiseConstantCorrelation


def _check(model1: MarketModel, model2: MarketModel) -> None:
    qassert.require(model1.initial_rates() == model2.initial_rates(), "initialRates do not match")
    qassert.require(
        model1.evolution().evolution_times() == model2.evolution().evolution_times(),
        "Evolution times do not match",
    )


def rate_vol_differences(model1: MarketModel, model2: MarketModel) -> list[float]:
    """Volatility of each rate that the first model has on top of the second one."""
    _check(model1, model2)
    total1 = model1.total_covariance(model1.number_of_steps() - 1)
    total2 = model2.total_covariance(model2.number_of_steps() - 1)
    maturities = model1.evolution().evolution_times()
    return [
        ieee.sqrt(ieee.divide(float(total1[i, i]) - float(total2[i, i]), maturities[i]))
        for i in range(total1.shape[1])
    ]


def rate_inst_vol_differences(model1: MarketModel, model2: MarketModel, index: int) -> list[float]:
    """The difference for one rate in each step."""
    _check(model1, model2)
    qassert.require(
        index < model1.evolution().number_of_steps(), "the index given is greater than the number of steps"
    )
    result: list[float] = []
    previous = 0.0
    for i, time in enumerate(model1.evolution().evolution_times()):
        difference = float(model1.covariance(i)[index, index]) - float(model2.covariance(i)[index, index])
        result.append(ieee.sqrt(ieee.divide(difference, time - previous)))
        previous = time
    return result


def coterminal_swap_pseudo_roots(
    correlation: PiecewiseConstantCorrelation, variances: Sequence[PiecewiseConstantVariance]
) -> list[Matrix]:
    """Each correlation matrix after the first one, with row ``j`` times the volatility of rate ``j``."""
    rate_times = variances[0].rate_times()
    qassert.require(correlation.times() == rate_times, "correlations and volatilities intertave")
    result: list[Matrix] = []
    for i in range(1, len(rate_times)):
        sqrt_tau = math.sqrt(rate_times[i] - rate_times[i - 1])
        correlations = correlation.correlation(i)
        volatilities = [variances[j].volatility(i) * sqrt_tau for j in range(correlations.shape[0])]
        result.append(correlations * np.asarray(volatilities, dtype=np.float64)[:, np.newaxis])
    return result
