"""These classes have a copy of the matrices they get, so what happens to them afterwards does not matter.

# C++ parity: lmmdriftcalculator.hpp:73, lmmnormaldriftcalculator.hpp:74, smmdriftcalculator.hpp:55,
# cmsmmdriftcalculator.hpp:58, pseudorootfacade.hpp:56, cashrebate.hpp:59 and ratepseudorootjacobian.hpp:62-145 have
# members of type ``Matrix``.
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib.math.matrix import Matrix
from pquantlib.models.marketmodels.curvestates.cm_swap_curve_state import CMSwapCurveState
from pquantlib.models.marketmodels.curvestates.coterminal_swap_curve_state import CoterminalSwapCurveState
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.cms_mm_drift_calculator import CMSMMDriftCalculator
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import LMMDriftCalculator
from pquantlib.models.marketmodels.driftcomputation.lmm_normal_drift_calculator import (
    LMMNormalDriftCalculator,
)
from pquantlib.models.marketmodels.driftcomputation.smm_drift_calculator import SMMDriftCalculator
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.models.pseudo_root_facade import PseudoRootFacade
from pquantlib.models.marketmodels.multi_product import CashFlow
from pquantlib.models.marketmodels.pathwisegreeks.rate_pseudo_root_jacobian import (
    RatePseudoRootJacobian,
    RatePseudoRootJacobianAllElements,
    RatePseudoRootJacobianNumerical,
)
from pquantlib.models.marketmodels.products.cash_rebate import MarketModelCashRebate

_TIMES = [0.5, 1.0, 1.5, 2.0]
_TAUS = [0.5, 0.5, 0.5]
_ZEROS = [0.0, 0.0, 0.0]
_RATES = [0.03, 0.04, 0.05]


def _pseudo_root() -> Matrix:
    return np.array([[0.10, 0.02], [0.11, 0.01], [0.12, 0.03]])


def test_drift_calculators() -> None:
    lmm, coterminal, cms = LMMCurveState(_TIMES), CoterminalSwapCurveState(_TIMES), CMSwapCurveState(_TIMES, 2)
    lmm.set_on_forward_rates(_RATES)
    coterminal.set_on_coterminal_swap_rates(_RATES)
    cms.set_on_cm_swap_rates(_RATES)

    def drifts(pseudo: Matrix, change: bool) -> list[float]:
        first = LMMDriftCalculator(pseudo, _ZEROS, _TAUS, 0, 0)
        second = LMMNormalDriftCalculator(pseudo, _TAUS, 0, 0)
        third = SMMDriftCalculator(pseudo, _ZEROS, _TAUS, 0, 0)
        fourth = CMSMMDriftCalculator(pseudo, _ZEROS, _TAUS, 0, 0, 2)
        if change:
            pseudo.fill(math.nan)
        results: list[float] = []
        result = [0.0, 0.0, 0.0]
        first.compute(lmm, result)
        results += result
        second.compute(lmm, result)
        results += result
        third.compute(coterminal, result)
        results += result
        fourth.compute(cms, result)
        return results + result

    assert drifts(_pseudo_root(), True) == drifts(_pseudo_root(), False)


def test_pseudo_root_facade() -> None:
    roots = [_pseudo_root() for _ in _TAUS]
    facade = PseudoRootFacade(roots, _TIMES, _RATES, _ZEROS)
    for root in roots:
        root.fill(math.nan)
    for i in range(facade.number_of_steps()):
        assert np.array_equal(facade.pseudo_root(i), _pseudo_root())


def test_cash_rebate() -> None:
    evolution = EvolutionDescription(_TIMES)
    amounts = np.array([[1.0, 2.0, 3.0]])
    rebate = MarketModelCashRebate(evolution, _TIMES[:3], amounts, 1)
    amounts.fill(math.nan)
    state = LMMCurveState(_TIMES)
    state.set_on_forward_rates(_RATES)
    flows, numbers = [[CashFlow(0, 0.0)]], [0]
    rebate.reset()
    rebate.next_time_step(state, numbers, flows)
    assert flows[0][0].amount == 1.0


def test_rate_pseudo_root_jacobians() -> None:
    ratios, gaussians, new_rates = [1.0, 0.985, 0.966, 0.942], [0.3, -0.2], [0.031, 0.042, 0.049]

    def results(change: bool) -> list[Matrix]:
        root, bumps = _pseudo_root(), [np.full((3, 2), 0.01), np.full((3, 2), -0.02)]
        numerical = RatePseudoRootJacobianNumerical(root, 0, 0, _TAUS, bumps, _ZEROS)
        analytic = RatePseudoRootJacobian(root, 0, 0, _TAUS, bumps, _ZEROS)
        elements = RatePseudoRootJacobianAllElements(root, 0, 0, _TAUS, _ZEROS)
        if change:
            for matrix in (root, *bumps):
                matrix.fill(math.nan)
        first, second, all_elements = np.zeros((2, 3)), np.zeros((2, 3)), [np.zeros((3, 2)) for _ in range(3)]
        numerical.get_bumps(_RATES, ratios, new_rates, gaussians, first)
        analytic.get_bumps(_RATES, ratios, new_rates, gaussians, second)
        elements.get_bumps(_RATES, ratios, new_rates, gaussians, all_elements)
        return [first, second, *all_elements]

    for changed, expected in zip(results(True), results(False), strict=True):
        assert np.array_equal(changed, expected)
