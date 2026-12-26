"""MarketModels sample: callable products in the LIBOR market model, with their deltas and vegas and an upper bound.

A lower bound comes from the exercise strategy of Longstaff and Schwartz. The deltas and the vegas are calculated along the
paths, once with a bump for each rate and once with one for each factor too, without and with caps among the instruments.

``run`` prices an inverse floater for five levels of the rates, as the C++ example does. ``bermudan`` prices a Bermudan
swaption and a callable swap; the C++ example has this function too, but does not call it. With the numbers of paths of C++,
which are the defaults, these take hours; pass smaller ``Paths`` for a quick look.

# C++ parity: Examples/MarketModels/MarketModels.cpp (v1.44.1).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from pquantlib.math.matrix import Matrix
from pquantlib.math.statistics.sequence_statistics import SequenceStatisticsInc
from pquantlib.math.statistics.statistics import Statistics
from pquantlib.models.marketmodels.accounting_engine import AccountingEngine
from pquantlib.models.marketmodels.browniangenerators.mt_brownian_generator import MTBrownianGeneratorFactory
from pquantlib.models.marketmodels.browniangenerators.sobol_brownian_generator import (
    SobolBrownianGeneratorBase,
    SobolBrownianGeneratorFactory,
)
from pquantlib.models.marketmodels.callability.collect_node_data import (
    collect_node_data,
    generic_longstaff_schwartz_regression,
)
from pquantlib.models.marketmodels.callability.ls_strategy import LongstaffSchwartzExerciseStrategy
from pquantlib.models.marketmodels.callability.nothing_exercise_value import NothingExerciseValue
from pquantlib.models.marketmodels.callability.swap_basis_system import SwapBasisSystem
from pquantlib.models.marketmodels.callability.swap_forward_basis_system import SwapForwardBasisSystem
from pquantlib.models.marketmodels.callability.swap_rate_trigger import SwapRateTrigger
from pquantlib.models.marketmodels.callability.upper_bound_engine import UpperBoundEngine
from pquantlib.models.marketmodels.correlations.exp_correlations import ExponentialForwardCorrelation
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription, money_market_measure
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_euler import LogNormalFwdRateEuler
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_pc import LogNormalFwdRatePc
from pquantlib.models.marketmodels.models.flat_vol import FlatVol
from pquantlib.models.marketmodels.multi_product import MarketModelMultiProduct
from pquantlib.models.marketmodels.pathwise_accounting_engine import PathwiseVegasOuterAccountingEngine
from pquantlib.models.marketmodels.pathwise_multi_product import MarketModelPathwiseMultiProduct
from pquantlib.models.marketmodels.pathwisegreeks.bump_instrument_jacobian import (
    Cap,
    OrthogonalizedBumpFinder,
    Swaption,
)
from pquantlib.models.marketmodels.pathwisegreeks.vega_bump_cluster import VegaBumpCollection
from pquantlib.models.marketmodels.products.call_specified_multiproduct import CallSpecifiedMultiProduct
from pquantlib.models.marketmodels.products.exercise_adapter import ExerciseAdapter
from pquantlib.models.marketmodels.products.multiproduct_composite import MultiProductComposite
from pquantlib.models.marketmodels.products.multistep_inverse_floater import MultiStepInverseFloater
from pquantlib.models.marketmodels.products.multistep_nothing import MultiStepNothing
from pquantlib.models.marketmodels.products.multistep_swap import MultiStepSwap
from pquantlib.models.marketmodels.products.pathwise_product_callspecified import (
    CallSpecifiedPathwiseMultiProduct,
)
from pquantlib.models.marketmodels.products.pathwise_product_inverse_floater import (
    MarketModelPathwiseInverseFloater,
)
from pquantlib.models.marketmodels.products.pathwise_product_swap import MarketModelPathwiseSwap
from pquantlib.models.marketmodels.utilities import is_in_subset


@dataclass(frozen=True, slots=True)
class Paths:
    """How many paths each step of a valuation simulates."""

    training: int
    pricing: int
    vegas: int
    outer: int = 256
    inner: int = 255


INVERSE_FLOATER_PATHS: Final = Paths(training=65536, pricing=65536, vegas=16384)
BERMUDAN_PATHS: Final = Paths(training=65536, pricing=16384, vegas=16384 * 64)

_NUMBER_OF_RATES: Final = 20
_ACCRUAL: Final = 0.5
_FIRST_TIME: Final = 0.5
_RATE_TIMES: Final = tuple(_FIRST_TIME + i * _ACCRUAL for i in range(_NUMBER_OF_RATES + 1))
_PAYMENT_TIMES: Final = tuple(_FIRST_TIME + (i + 1) * _ACCRUAL for i in range(_NUMBER_OF_RATES))
# Exercise is possible at each time of a rate but the last.
_EXERCISE_TIMES: Final = _RATE_TIMES[:-1]
_SEED: Final = 12332
_INITIAL_NUMERAIRE_VALUE: Final = 0.95


def _vega_bumps(factorwise: bool, market_model: FlatVol, do_caps: bool) -> list[list[Matrix]]:
    multiplier_cut_off = 50.0  # A bump whose vector grows by more than this is left out,
    projection_tolerance = 1e-4  # and one whose projection is shorter than this before scaling.
    rates = market_model.number_of_rates()
    strike = market_model.initial_rates()[0]
    caps = [Cap(i, i + 1, strike) for i in range(rates - 1)] if do_caps else []
    swaptions = [Swaption(i, rates) for i in range(rates)]
    return OrthogonalizedBumpFinder(
        VegaBumpCollection(market_model, factorwise), swaptions, caps, multiplier_cut_off, projection_tolerance
    ).get_vega_bumps()


class _Valuation:
    """The market model and the exercise strategy for one product."""

    def __init__(
        self,
        product: MarketModelMultiProduct,
        basis_system: SwapBasisSystem | SwapForwardBasisSystem,
        rate_level: float,
        paths: Paths,
    ) -> None:
        self._product = product
        self._paths = paths
        rate_times = list(_RATE_TIMES)
        # A rebate and a control that are nothing: they are expected, but nothing happens when the product ends.
        self.null_rebate = NothingExerciseValue(rate_times)
        control = NothingExerciseValue(rate_times)

        # The product with a naive strategy, exercise above a level, knows when the rates have to be evolved.
        naive_strategy = SwapRateTrigger(rate_times, [0.05] * len(_EXERCISE_TIMES), list(_EXERCISE_TIMES))
        self.evolution: EvolutionDescription = CallSpecifiedMultiProduct(
            product, naive_strategy, ExerciseAdapter(self.null_rebate)
        ).evolution()

        # These numbers would usually come from a calibration.
        vol_level = 0.11
        self.market_model = FlatVol(
            [vol_level] * _NUMBER_OF_RATES,
            ExponentialForwardCorrelation(rate_times, vol_level, 0.2, 1.0),
            self.evolution,
            min(5, _NUMBER_OF_RATES),
            [rate_level] * _NUMBER_OF_RATES,
            [0.02] * _NUMBER_OF_RATES,
        )
        self._generator_factory = SobolBrownianGeneratorFactory(
            SobolBrownianGeneratorBase.Ordering.DIAGONAL, _SEED
        )
        self._numeraires = money_market_measure(self.evolution)
        self._evolver = LogNormalFwdRatePc(self.market_model, self._generator_factory, self._numeraires)

        self._start = time.process_time()
        node_data = collect_node_data(
            self._evolver, product, basis_system, self.null_rebate, control, paths.training
        )
        self._strategy_built = time.process_time()
        basis_coefficients, _ = generic_longstaff_schwartz_regression(node_data)
        self.exercise_strategy = LongstaffSchwartzExerciseStrategy(
            basis_system, basis_coefficients, self.evolution, self._numeraires, self.null_rebate, control
        )

    def callable_product(self) -> CallSpecifiedMultiProduct:
        """The product that ends at the exercise, without a payment."""
        return CallSpecifiedMultiProduct(
            self._product, self.exercise_strategy, ExerciseAdapter(self.null_rebate)
        )

    def print_values(self, products: Sequence[MarketModelMultiProduct]) -> None:
        """The values of the products on the same paths; those of callable ones are lower bounds."""
        composite = MultiProductComposite()
        for product in products:
            composite.add(product)
        composite.finalize()
        statistics = SequenceStatisticsInc()
        AccountingEngine(self._evolver, composite, _INITIAL_NUMERAIRE_VALUE).multiple_path_values(
            statistics, self._paths.pricing
        )
        priced = time.process_time()
        for mean in statistics.mean():
            print(f"{mean:g}")
        print(f" time to build strategy, {self._strategy_built - self._start:g}, seconds.")
        print(f" time to price, {priced - self._strategy_built:g}, seconds.")

    def print_greeks(self, pathwise_product: MarketModelPathwiseMultiProduct) -> None:
        for do_caps in (False, True):
            for factorwise in (False, True):
                evolver = LogNormalFwdRateEuler(self.market_model, self._generator_factory, self._numeraires)
                engine = PathwiseVegasOuterAccountingEngine(
                    evolver,
                    CallSpecifiedPathwiseMultiProduct(pathwise_product, self.exercise_strategy),
                    self.market_model,
                    _vega_bumps(factorwise, self.market_model, do_caps),
                    _INITIAL_NUMERAIRE_VALUE,
                )
                values: list[float] = []
                errors: list[float] = []
                engine.multiple_path_values(values, errors, self._paths.vegas)

                print("vega output ")
                print(f" factorwise bumping {int(factorwise)}")
                print(f" doCaps {int(do_caps)}")
                print(f" price estimate, {values[0]:g}")
                first_vega = 1 + _NUMBER_OF_RATES
                for i in range(_NUMBER_OF_RATES):
                    print(f" Delta, {i}, {values[1 + i]:g}, {errors[1 + i]:g}")
                total_vega = 0.0
                for i, (vega, error) in enumerate(
                    zip(values[first_vega:], errors[first_vega:], strict=True)
                ):
                    print(f" vega, {i}, {vega:g} ,{error:g}")
                    total_vega += vega
                print(f" total Vega, {total_vega:g}")

    def print_upper_bound(self) -> None:
        """How much more than the lower bound the product can be worth at most."""
        factory = MTBrownianGeneratorFactory(_SEED + 142)
        outer_evolver = LogNormalFwdRatePc(self.market_model, factory, self._numeraires)
        is_exercise_time = is_in_subset(
            self.evolution.evolution_times(), self.exercise_strategy.exercise_times()
        )
        inner_evolvers = [
            LogNormalFwdRatePc(self.market_model, factory, self._numeraires, step)
            for step, exercise in enumerate(is_exercise_time)
            if exercise
        ]
        engine = UpperBoundEngine(
            outer_evolver,
            inner_evolvers,
            self._product,
            self.null_rebate,
            self._product,
            self.null_rebate,
            self.exercise_strategy,
            _INITIAL_NUMERAIRE_VALUE,
        )
        statistics = Statistics()
        start = time.process_time()
        engine.multiple_path_values(statistics, self._paths.outer, self._paths.inner)
        end = time.process_time()
        print(
            f" Upper - lower is, {statistics.mean():g}, with standard error {statistics.error_estimate():g}"
        )
        print(f" time to compute upper bound is,  {end - start:g}, seconds.")


def _print_paths(paths: Paths) -> None:
    print(f"training paths, {paths.training}")
    print(f"paths, {paths.pricing}")
    print(f"vega Paths, {paths.vegas}")


def bermudan(paths: Paths = BERMUDAN_PATHS) -> None:
    """A payer swap, a receiver swap, the Bermudan swaption on the first and the second with the right to end it."""
    rate_times = list(_RATE_TIMES)
    accruals = [_ACCRUAL] * _NUMBER_OF_RATES
    fixed_rate = 0.05
    payer_swap = MultiStepSwap(rate_times, accruals, accruals, list(_PAYMENT_TIMES), fixed_rate, True)
    receiver_swap = MultiStepSwap(rate_times, accruals, accruals, list(_PAYMENT_TIMES), fixed_rate, False)
    _print_paths(paths)
    valuation = _Valuation(
        receiver_swap, SwapBasisSystem(rate_times, list(_EXERCISE_TIMES)), rate_level=0.05, paths=paths
    )
    bermudan_swaption = CallSpecifiedMultiProduct(
        MultiStepNothing(valuation.evolution), valuation.exercise_strategy, payer_swap
    )
    valuation.print_values([payer_swap, receiver_swap, bermudan_swaption, valuation.callable_product()])
    valuation.print_greeks(
        MarketModelPathwiseSwap(rate_times, accruals, [fixed_rate] * _NUMBER_OF_RATES, -1.0)
    )
    valuation.print_upper_bound()


def inverse_floater(rate_level: float, paths: Paths = INVERSE_FLOATER_PATHS) -> None:
    """An inverse floater without and with the right to end it."""
    rate_times = list(_RATE_TIMES)
    strike = 0.15
    terms = (
        rate_times,
        [_ACCRUAL] * _NUMBER_OF_RATES,
        [_ACCRUAL] * _NUMBER_OF_RATES,
        [strike] * _NUMBER_OF_RATES,
        [2.0] * _NUMBER_OF_RATES,  # multipliers
        [0.0] * _NUMBER_OF_RATES,  # spreads
        list(_PAYMENT_TIMES),
        True,
    )
    product = MultiStepInverseFloater(*terms)
    print(" inverse floater ")
    print(f" fixed strikes :  {strike:g}")
    print(f" number rates :  {_NUMBER_OF_RATES}")
    _print_paths(paths)
    print(f" rate level {rate_level:g}")
    valuation = _Valuation(
        product, SwapForwardBasisSystem(rate_times, list(_EXERCISE_TIMES)), rate_level, paths
    )
    valuation.print_values([product, valuation.callable_product()])
    valuation.print_greeks(MarketModelPathwiseInverseFloater(*terms))
    valuation.print_upper_bound()


def run(paths: Paths = INVERSE_FLOATER_PATHS) -> None:
    for percent in range(5, 10):
        inverse_floater(percent / 100.0, paths)


if __name__ == "__main__":
    run()
