"""Products that are copied in the middle of a path against C++: the copy goes on where the product is."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.models.marketmodels.callability.nothing_exercise_value import NothingExerciseValue
from pquantlib.models.marketmodels.callability.swap_rate_trigger import SwapRateTrigger
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.multi_product import CashFlow, MarketModelMultiProduct
from pquantlib.models.marketmodels.pathwise_multi_product import (
    MarketModelPathwiseMultiProduct,
    PathwiseCashFlow,
)
from pquantlib.models.marketmodels.products.call_specified_multiproduct import CallSpecifiedMultiProduct
from pquantlib.models.marketmodels.products.cash_rebate import MarketModelCashRebate
from pquantlib.models.marketmodels.products.exercise_adapter import ExerciseAdapter
from pquantlib.models.marketmodels.products.multiproduct_composite import MultiProductComposite
from pquantlib.models.marketmodels.products.multistep_coinitial_swaps import MultiStepCoinitialSwaps
from pquantlib.models.marketmodels.products.multistep_coterminal_swaps import MultiStepCoterminalSwaps
from pquantlib.models.marketmodels.products.multistep_coterminal_swaptions import MultiStepCoterminalSwaptions
from pquantlib.models.marketmodels.products.multistep_forwards import MultiStepForwards
from pquantlib.models.marketmodels.products.multistep_inverse_floater import MultiStepInverseFloater
from pquantlib.models.marketmodels.products.multistep_optionlets import MultiStepOptionlets
from pquantlib.models.marketmodels.products.multistep_pathwise_wrapper import MultiProductPathwiseWrapper
from pquantlib.models.marketmodels.products.multistep_period_caplet_swaptions import (
    MultiStepPeriodCapletSwaptions,
)
from pquantlib.models.marketmodels.products.multistep_ratchet import MultiStepRatchet
from pquantlib.models.marketmodels.products.multistep_swap import MultiStepSwap
from pquantlib.models.marketmodels.products.multistep_swaption import MultiStepSwaption
from pquantlib.models.marketmodels.products.multistep_tarn import MultiStepTarn
from pquantlib.models.marketmodels.products.pathwise_product_callspecified import (
    CallSpecifiedPathwiseMultiProduct,
)
from pquantlib.models.marketmodels.products.pathwise_product_caplet import (
    MarketModelPathwiseMultiCaplet,
    MarketModelPathwiseMultiDeflatedCap,
    MarketModelPathwiseMultiDeflatedCaplet,
)
from pquantlib.models.marketmodels.products.pathwise_product_cashrebate import MarketModelPathwiseCashRebate
from pquantlib.models.marketmodels.products.pathwise_product_inverse_floater import (
    MarketModelPathwiseInverseFloater,
)
from pquantlib.models.marketmodels.products.pathwise_product_swap import MarketModelPathwiseSwap
from pquantlib.models.marketmodels.products.pathwise_product_swaption import (
    MarketModelPathwiseCoterminalSwaptionsDeflated,
)
from pquantlib.models.marketmodels.products.single_product_composite import SingleProductComposite
from pquantlib.payoffs import OptionType, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.testing.reference_reader import load
from tests.outcomes import check

type _Product = MarketModelMultiProduct | MarketModelPathwiseMultiProduct

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/models/marketmodels/cloned/products")["cases"]
}
_TIMES: Final = [1.0, 2.0, 3.0, 4.0, 5.0]
_PAYMENTS: Final = [2.0, 3.0, 4.0, 5.0]
_ONES: Final = [1.0] * 4
_STRIKES: Final = [0.03, 0.035, 0.04, 0.045]
_RATES: Final = [
    [0.040, 0.042, 0.044, 0.046],
    [0.040, 0.055, 0.050, 0.048],
    [0.040, 0.055, 0.031, 0.036],
    [0.040, 0.055, 0.031, 0.061],
]


def _state(step: int, first: int) -> LMMCurveState:
    s = LMMCurveState(_TIMES)
    s.set_on_forward_rates(_RATES[step], first)
    return s


def _step(p: _Product, i: int) -> tuple[list[list[list[object]]], bool]:
    products, size = p.number_of_products(), p.max_number_of_cash_flows_per_product_per_step()
    numbers = [0] * products
    if isinstance(p, MarketModelPathwiseMultiProduct):
        # the pathwise products need the rates of the past too
        greeks = [[PathwiseCashFlow(0, [0.0] * 5) for _ in range(size)] for _ in range(products)]
        done = p.next_time_step(_state(i, 0), numbers, greeks)
        return [[[f.time_index, f.amount] for f in row[:n]] for row, n in zip(greeks, numbers, strict=True)], done
    flows = [[CashFlow() for _ in range(size)] for _ in range(products)]
    done = p.next_time_step(_state(i, i), numbers, flows)
    return [[[f.time_index, f.amount] for f in row[:n]] for row, n in zip(flows, numbers, strict=True)], done


def _rest(p: _Product, i: int, done: bool) -> list[Any]:
    steps: list[Any] = []
    while i < len(_PAYMENTS) and not done:
        flows, done = _step(p, i)
        steps.append(flows)
        i += 1
    return steps


def _copied(p: _Product, steps: int) -> dict[str, Any]:
    before: list[Any] = []
    done = False
    p.reset()
    for i in range(steps):
        if not done:
            flows, done = _step(p, i)
            before.append(flows)
    other = p.clone()
    of_copy, of_product = _rest(other, steps, done), _rest(p, steps, done)
    other.reset()
    return {"before": before, "copy": of_copy, "product": of_product, "copy after a reset": _rest(other, 0, False)}


def _calls(n: int) -> list[StrikedTypePayoff]:
    return [PlainVanillaPayoff(OptionType.Call, k) for k in _STRIKES[:n]]


def _trigger(rate: float) -> SwapRateTrigger:
    return SwapRateTrigger(_TIMES, [rate] * 3, [1.0, 2.0, 3.0])


def _forwards() -> MultiStepForwards:
    return MultiStepForwards(_TIMES, _ONES, _PAYMENTS, _STRIKES)


def _swap() -> MultiStepSwap:
    return MultiStepSwap(_TIMES, _ONES, _ONES, _PAYMENTS, 0.04)


def _ratchet() -> MultiStepRatchet:
    return MultiStepRatchet(_TIMES, _ONES, _PAYMENTS, 1.0, 1.0, 0.001, -0.001, 0.02)


def _pathwise_swap() -> MarketModelPathwiseSwap:
    return MarketModelPathwiseSwap(_TIMES, _ONES, _STRIKES)


def _evolution() -> EvolutionDescription:
    return EvolutionDescription(_TIMES, [1.0, 2.0, 3.0, 4.0])


_AMOUNTS: Final = np.array([[0.01 * (i + 1) + 0.001 * j for j in range(4)] for i in range(2)])


def _with_rebate() -> CallSpecifiedMultiProduct:
    exercises = [1.0, 2.0, 3.0]
    rebate = MarketModelCashRebate(EvolutionDescription(_TIMES, exercises), exercises, np.full((1, 3), 0.01), 1)
    return CallSpecifiedMultiProduct(_swap(), _trigger(0.045), rebate)


def _disabled() -> CallSpecifiedMultiProduct:
    p = CallSpecifiedMultiProduct(_swap(), _trigger(0.045))
    p.disable_callability()
    return p


def _several[C: (MultiProductComposite, SingleProductComposite)](composite: C) -> C:
    composite.add(_ratchet(), 2.0)
    composite.subtract(_forwards())
    composite.finalize()
    return composite


def _nested() -> MultiProductComposite:
    composite = MultiProductComposite()
    composite.add(CallSpecifiedMultiProduct(_swap(), _trigger(0.045)))
    composite.add(_several(MultiProductComposite()))
    composite.finalize()
    return composite


_PRODUCTS: Final[dict[str, Callable[[], _Product]]] = {
    "forwards": _forwards,
    "swap": _swap,
    "ratchet": _ratchet,
    "optionlets": lambda: MultiStepOptionlets(
        _TIMES, _ONES, _PAYMENTS, [PlainVanillaPayoff(OptionType.Call, 0.04) for _ in range(4)]
    ),
    "TARN": lambda: MultiStepTarn(
        _TIMES, _ONES, _ONES, _PAYMENTS, _PAYMENTS, 0.05, [0.07] * 4, _ONES, [0.0] * 4
    ),
    "inverse floater": lambda: MultiStepInverseFloater(
        _TIMES, _ONES, _ONES, [0.07] * 4, _ONES, [0.001] * 4, _PAYMENTS
    ),
    "coterminal swaps": lambda: MultiStepCoterminalSwaps(_TIMES, _ONES, _ONES, _PAYMENTS, 0.04),
    "coinitial swaps": lambda: MultiStepCoinitialSwaps(_TIMES, _ONES, _ONES, _PAYMENTS, 0.04),
    "coterminal swaptions": lambda: MultiStepCoterminalSwaptions(_TIMES, _PAYMENTS, _calls(4)),
    "swaption": lambda: MultiStepSwaption(_TIMES, 2, 4, _calls(1)[0]),
    "caplets and swaptions of two periods": lambda: MultiStepPeriodCapletSwaptions(
        _TIMES, [3.0, 5.0], [3.0, 5.0], _calls(2), _calls(2), 2, 0
    ),
    "rebate": lambda: MarketModelCashRebate(_evolution(), _PAYMENTS, _AMOUNTS, 2),
    "exercise value": lambda: ExerciseAdapter(NothingExerciseValue(_TIMES)),
    "callable, called at the second time": lambda: CallSpecifiedMultiProduct(_swap(), _trigger(0.045)),
    "callable, called at once": lambda: CallSpecifiedMultiProduct(_swap(), _trigger(0.04)),
    "callable, not called": lambda: CallSpecifiedMultiProduct(_swap(), _trigger(0.1)),
    "callable with a rebate": _with_rebate,
    "callable, but disabled": _disabled,
    "several products": lambda: _several(MultiProductComposite()),
    "several products as one": lambda: _several(SingleProductComposite()),
    "a callable and several products": _nested,
    "pathwise swap": _pathwise_swap,
    "pathwise caplets": lambda: MarketModelPathwiseMultiCaplet(_TIMES, _ONES, _PAYMENTS, _STRIKES),
    "pathwise deflated caplets": lambda: MarketModelPathwiseMultiDeflatedCaplet(
        _TIMES, _ONES, _PAYMENTS, _STRIKES
    ),
    "pathwise deflated cap": lambda: MarketModelPathwiseMultiDeflatedCap(
        _TIMES, _ONES, _PAYMENTS, 0.035, [(0, 2), (1, 4)]
    ),
    "pathwise rebate": lambda: MarketModelPathwiseCashRebate(_evolution(), _PAYMENTS, _AMOUNTS, 2),
    "pathwise inverse floater": lambda: MarketModelPathwiseInverseFloater(
        _TIMES, _ONES, _ONES, [0.07] * 4, _ONES, [0.001] * 4, _PAYMENTS
    ),
    "pathwise swaptions": lambda: MarketModelPathwiseCoterminalSwaptionsDeflated(_TIMES, _STRIKES),
    "pathwise callable, called at the second time": lambda: CallSpecifiedPathwiseMultiProduct(
        _pathwise_swap(), _trigger(0.045)
    ),
    "pathwise callable, not called": lambda: CallSpecifiedPathwiseMultiProduct(_pathwise_swap(), _trigger(0.1)),
    "pathwise swap in a wrapper": lambda: MultiProductPathwiseWrapper(_pathwise_swap()),
}


@pytest.mark.parametrize("name", _PRODUCTS)
def test_copy_goes_on_where_the_product_is(name: str) -> None:
    for steps in (1, 2):
        check(_copied(_PRODUCTS[name](), steps), _EXPECTED[name][f"after {steps}"], f"{name} after {steps}")


def test_each_product_has_its_own_strategy() -> None:
    strategy = SwapRateTrigger(_TIMES, [0.045, 0.045, 0.02], [1.0, 2.0, 3.0])
    a, b = CallSpecifiedMultiProduct(_swap(), strategy), CallSpecifiedMultiProduct(_ratchet(), strategy)
    a.reset()
    b.reset()
    check([[_step(p, i)[0] for p in (a, b)] for i in range(3)], _EXPECTED["two products on one strategy"])
    assert set(_PRODUCTS) | {"two products on one strategy"} == set(_EXPECTED)
