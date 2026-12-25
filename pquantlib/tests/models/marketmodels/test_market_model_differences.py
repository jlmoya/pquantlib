"""Differences between market models and swaption volatilities in a market model, against C++."""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from pquantlib.math.matrix import Matrix
from pquantlib.models.marketmodels.correlations.exp_correlations import (
    ExponentialForwardCorrelation,
    exponential_correlations,
)
from pquantlib.models.marketmodels.correlations.time_homogeneous_forward_correlation import (
    TimeHomogeneousForwardCorrelation,
)
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.market_model import MarketModel
from pquantlib.models.marketmodels.market_model_differences import (
    coterminal_swap_pseudo_roots,
    rate_inst_vol_differences,
    rate_vol_differences,
)
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.models.piecewise_constant_abcd_variance import (
    PiecewiseConstantAbcdVariance,
)
from pquantlib.models.marketmodels.models.piecewise_constant_variance import PiecewiseConstantVariance
from pquantlib.models.marketmodels.piecewise_constant_correlation import PiecewiseConstantCorrelation
from pquantlib.models.marketmodels.swap_forward_mappings import SwapForwardMappings
from pquantlib.testing.reference_reader import load
from tests.outcomes import check, outcome

_DIFFERENCES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/models/marketmodels/marketmodel/differences")["cases"]
}
_MAPPINGS: Final[dict[str, Any]] = {
    c["name"]: c for c in load("java/models/marketmodels/swapforwardmappings")["cases"]
}
_TIMES: Final = [0.5, 1.25, 2.0, 3.5]


def _flat(steps: list[float], vol: float, slope: float, first: float) -> FlatVol:
    n = len(_TIMES) - 1
    correlation = ExponentialForwardCorrelation(_TIMES, 0.5, 0.2, 1.0, _TIMES[:-1])
    rates = [first + 0.005 * i for i in range(n)]
    evolution = EvolutionDescription(_TIMES, steps)
    return FlatVol([vol + slope * i for i in range(n)], correlation, evolution, n, rates, [0.0] * n)


class _Correlations(PiecewiseConstantCorrelation):
    def __init__(self, times: list[float]) -> None:
        self._times = times
        self._matrices: list[Matrix] = [
            np.array([[1.0 if j == k else 0.9 - 0.1 * i - 0.05 * (j + k) for k in range(3)] for j in range(3)])
            for i in range(len(times))
        ]

    def times(self) -> list[float]:
        return self._times

    def rate_times(self) -> list[float]:
        return self._times

    def correlations(self) -> list[Matrix]:
        return self._matrices

    def number_of_rates(self) -> int:
        return 3


class _Variances(PiecewiseConstantVariance):
    def __init__(self, times: list[float], vol: float) -> None:
        self._times = times
        self._volatilities = [vol + 0.01 * i for i in range(len(times))]

    def variances(self) -> list[float]:
        return [v * v for v in self._volatilities]

    def volatilities(self) -> list[float]:
        return self._volatilities

    def rate_times(self) -> list[float]:
        return self._times


def test_differences_of_volatilities() -> None:
    steps = _TIMES[:-1]
    high, low = _flat(steps, 0.2, 0.01, 0.03), _flat(steps, 0.15, 0.02, 0.03)
    actual = {
        "rates": rate_vol_differences(high, low),
        "negative": rate_vol_differences(low, high),
        "instantaneous": [rate_inst_vol_differences(high, low, i) for i in range(3)],
        "instantaneous, negative": rate_inst_vol_differences(low, high, 1),
    }
    check(actual, _DIFFERENCES["volatilities"])


def test_coterminal_swap_pseudo_roots() -> None:
    roots = coterminal_swap_pseudo_roots(_Correlations(_TIMES), [_Variances(_TIMES, v) for v in (0.2, 0.25, 0.3)])
    check(roots, _DIFFERENCES["pseudo roots"])


def test_messages() -> None:
    steps = _TIMES[:-1]
    high, low = _flat(steps, 0.2, 0.01, 0.03), _flat(steps, 0.15, 0.02, 0.03)
    other, coarse = _flat(steps, 0.15, 0.0, 0.04), _flat(steps[1:], 0.15, 0.0, 0.03)
    abcd = [PiecewiseConstantAbcdVariance(0.0, 0.1, 0.5, 0.1, 2, _TIMES)] * 3
    actual = [
        outcome(lambda: rate_vol_differences(high, other)),
        outcome(lambda: rate_vol_differences(high, coarse)),
        outcome(lambda: rate_inst_vol_differences(high, other, 0)),
        outcome(lambda: rate_inst_vol_differences(high, coarse, 0)),
        outcome(lambda: rate_inst_vol_differences(high, low, 3)),
        outcome(lambda: coterminal_swap_pseudo_roots(ExponentialForwardCorrelation(_TIMES), abcd)),
        outcome(lambda: coterminal_swap_pseudo_roots(_Correlations(_TIMES), abcd)),
        outcome(lambda: SwapForwardMappings.swaption_implied_volatility(high, 2, 2)),
        outcome(lambda: SwapForwardMappings.swaption_implied_volatility(high, 2, 1)),
    ]
    check(actual, _DIFFERENCES["messages"])


class _RisingVolatilities(MarketModel):
    """One factor, with a volatility that rises from rate to rate and is the same in every step."""

    def __init__(self) -> None:
        super().__init__()
        self._evolution = EvolutionDescription([1.0, 2.0, 3.0, 4.0, 5.0])

    def initial_rates(self) -> list[float]:
        return [0.05] * 4

    def displacements(self) -> list[float]:
        return [0.0] * 4

    def evolution(self) -> EvolutionDescription:
        return self._evolution

    def number_of_rates(self) -> int:
        return 4

    def number_of_factors(self) -> int:
        return 1

    def number_of_steps(self) -> int:
        return self._evolution.number_of_steps()

    def pseudo_root(self, i: int) -> Matrix:
        return np.array([[0.1 + 0.02 * j] for j in range(4)])


def test_forward_swap_jacobians() -> None:
    fixture = _MAPPINGS["fixture"]["expected"]
    lmm = LMMCurveState(fixture["rateTimes"])
    lmm.set_on_forward_rates(fixture["forwards"])
    expected = _MAPPINGS["coinitialSwapForwardJacobian"]["expected"]["jacobian"]
    check(SwapForwardMappings.coinitial_swap_forward_jacobian(lmm), expected)
    for span in range(1, fixture["nbRates"]):
        expected = _MAPPINGS[f"cmSwapForwardJacobian_span{span}"]["expected"]["jacobian"]
        check(SwapForwardMappings.cm_swap_forward_jacobian(lmm, span), expected, f"{span}")


def test_swaption_implied_volatility() -> None:
    fixture = _MAPPINGS["fixture"]["expected"]
    times: list[float] = fixture["rateTimes"]
    lmm = LMMCurveState(times)
    lmm.set_on_forward_rates(fixture["forwards"])
    correlation = TimeHomogeneousForwardCorrelation(exponential_correlations(times, 0.5, 0.2), times)
    for start in range(1, fixture["nbRates"] - 2, 5):
        case = _MAPPINGS[f"swaptionImpliedVolatility_start{start}"]
        end: int = case["inputs"]["endIndex"]
        model = FlatVol(
            fixture["volatilities"],
            correlation,
            EvolutionDescription(times),
            fixture["nbRates"],
            lmm.forward_rates(),
            fixture["displacements"],
        )
        actual = {
            "impliedVol": SwapForwardMappings.swaption_implied_volatility(model, start, end),
            "swapRate": lmm.cm_swap_rate(start, end - start),
            "swapAnnuity": lmm.cm_swap_annuity(start, start, end - start) * fixture["discountFactors"][start],
        }
        check(actual, case["expected"], f"{start}")
    for start in range(4):
        for end in range(start + 1, 5):
            actual = SwapForwardMappings.swaption_implied_volatility(_RisingVolatilities(), start, end)
            name = f"risingVolatilities_{start}_{end}"
            check(actual, _MAPPINGS[name]["expected"]["impliedVol"], name)
