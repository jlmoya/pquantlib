"""BinomialDoubleBarrierEngine: binomial trees for double-barrier options.

# C++ parity: ql/experimental/barrieroption/binomialdoublebarrierengine.hpp (v1.43) —
# ``template <class T, class D = DiscretizedDoubleBarrierOption> class BinomialDoubleBarrierEngine``.

The template arguments are keyword arguments that take the classes themselves: ``tree`` is any tree of
``methods.lattices.binomial_tree`` or ``experimental.lattices.extended_binomial_tree``, and ``discretization`` one of the
two assets of :mod:`~pquantlib.experimental.barrieroption.discretized_double_barrier_option`.

As in C++ theta is the difference between the middle node of the second step and the value today, not the theta of the
Black-Scholes equation that ``BinomialVanillaEngine`` returns.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.experimental.barrieroption.discretized_double_barrier_option import (
    DiscretizedDermanKaniDoubleBarrierOption,
    DiscretizedDoubleBarrierOption,
)
from pquantlib.instruments.double_barrier_option import DoubleBarrierOptionArguments
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math.ieee import divide
from pquantlib.methods.lattices.bsm_lattice import BlackScholesLattice
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency
from pquantlib.time.time_grid import TimeGrid

if TYPE_CHECKING:
    from pquantlib.experimental.lattices.extended_binomial_tree import ExtendedBinomialTree
    from pquantlib.methods.lattices.binomial_tree import BinomialTree
    from pquantlib.processes.stochastic_process_1d import StochasticProcess1D

    type DoubleBarrierTreeBuilder = Callable[
        [StochasticProcess1D, float, int, float], BinomialTree | ExtendedBinomialTree
    ]
    type DoubleBarrierDiscretization = (
        type[DiscretizedDoubleBarrierOption] | type[DiscretizedDermanKaniDoubleBarrierOption]
    )


class BinomialDoubleBarrierEngine(GenericEngine[DoubleBarrierOptionArguments, OneAssetOptionResults]):
    """Value, delta, gamma and theta of a double-barrier option from a binomial tree."""

    def __init__(
        self,
        process: GeneralizedBlackScholesProcess,
        time_steps: int,
        *,
        tree: DoubleBarrierTreeBuilder,
        discretization: DoubleBarrierDiscretization = DiscretizedDoubleBarrierOption,
    ) -> None:
        super().__init__(DoubleBarrierOptionArguments(), OneAssetOptionResults())
        qassert.require(time_steps > 0, f"timeSteps must be positive, {time_steps} not allowed")
        self._process: GeneralizedBlackScholesProcess = process
        self._time_steps: int = time_steps
        self._tree: DoubleBarrierTreeBuilder = tree
        self._discretization: DoubleBarrierDiscretization = discretization
        process.register_with(self)

    def calculate(self) -> None:
        """# C++ parity: binomialdoublebarrierengine.hpp:70-168."""
        args = self._arguments
        results = self._results
        exercise = args.exercise
        assert exercise is not None

        process = self._process
        rfdc = process.risk_free_rate().day_counter()
        divdc = process.dividend_yield().day_counter()
        voldc = process.black_volatility().day_counter()
        volcal = process.black_volatility().calendar()

        s0 = process.state_variable().value()
        qassert.require(s0 > 0.0, "negative or null underlying given")
        maturity_date = exercise.last_date()
        v = process.black_volatility().black_vol(maturity_date, s0)
        r = (
            process.risk_free_rate()
            .zero_rate(maturity_date, Compounding.Continuous, Frequency.NoFrequency, result_day_counter=rfdc)
            .rate()
        )
        q = (
            process.dividend_yield()
            .zero_rate(maturity_date, Compounding.Continuous, Frequency.NoFrequency, result_day_counter=divdc)
            .rate()
        )
        reference_date = process.risk_free_rate().reference_date()

        payoff = args.payoff
        if not isinstance(payoff, StrikedTypePayoff):
            qassert.fail("non-striked payoff given")

        maturity = rfdc.year_fraction(reference_date, maturity_date)

        # binomial trees with constant coefficients
        bs = GeneralizedBlackScholesProcess(
            x0=process.state_variable(),
            dividend_ts=FlatForward.from_rate(reference_date, q, divdc),
            risk_free_ts=FlatForward.from_rate(reference_date, r, rfdc),
            black_vol_ts=BlackConstantVol(
                reference_date=reference_date, calendar=volcal, day_counter=voldc, volatility=v
            ),
        )

        grid = TimeGrid.regular(end=maturity, steps=self._time_steps)
        tree = self._tree(bs, maturity, self._time_steps, payoff.strike())
        lattice = BlackScholesLattice(tree, r, maturity, self._time_steps)

        option = self._discretization(args, process, grid)
        option.initialize(lattice, maturity)

        # Partial derivatives from various points in the tree (J.C. Hull, "Options, Futures and other derivatives",
        # 6th edition, pp. 397/398): gamma from the three nodes of the second step, delta from the two of the first.
        option.rollback(grid[2])
        va2 = option.values
        qassert.require(len(va2) == 3, "Expect 3 nodes in grid at second step")
        p2d, p2m, p2u = (float(x) for x in va2)
        s2d, s2m, s2u = (lattice.underlying(2, i) for i in range(3))
        delta2u = divide(p2u - p2m, s2u - s2m)
        delta2d = divide(p2m - p2d, s2m - s2d)
        gamma = divide(delta2u - delta2d, (s2u - s2d) / 2)

        option.rollback(grid[1])
        va = option.values
        qassert.require(len(va) == 2, "Expect 2 nodes in grid at first step")
        p1d, p1u = (float(x) for x in va)
        delta = divide(p1u - p1d, lattice.underlying(1, 1) - lattice.underlying(1, 0))

        option.rollback(0.0)
        p0 = option.present_value()

        results.value = p0
        results.delta = delta
        results.gamma = gamma
        results.theta = (p2m - p0) / grid[2]


__all__ = ["BinomialDoubleBarrierEngine"]
