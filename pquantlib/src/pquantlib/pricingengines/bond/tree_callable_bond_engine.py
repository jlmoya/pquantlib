"""TreeCallableFixedRateBondEngine — short-rate lattice engine for callable bonds.

# C++ parity: ql/experimental/callablebonds/treecallablebondengine.{hpp,cpp} (v1.44.1).

The curve of a term-structure consistent model comes before the one given to the engine. A spread stays on a lattice
that was built for a given time grid until the model or the curve changes, also after the spread has gone from the
arguments, as in C++.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pquantlib import qassert
from pquantlib.instruments.callable_bond import (
    CallableBondArguments,
    CallableBondResults,
)
from pquantlib.methods.lattices.discretized_callable_fixed_rate_bond import (
    DiscretizedCallableFixedRateBond,
)
from pquantlib.models.shortrate.short_rate_tree import ShortRateTree
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.lattice_short_rate_model_engine import LatticeShortRateModelEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import (
    TermStructureConsistentModelLike,
)
from pquantlib.time.time_grid import TimeGrid

if TYPE_CHECKING:
    from pquantlib.models.model import ShortRateModel
    from pquantlib.termstructures.yield_term_structure import YieldTermStructure


class TreeCallableFixedRateBondEngine(LatticeShortRateModelEngine[CallableBondArguments, CallableBondResults]):
    """Numerical-lattice callable fixed-rate bond engine.

    # C++ parity: ``class TreeCallableFixedRateBondEngine`` (treecallablebondengine.hpp:33-59).
    """

    def __init__(
        self,
        model: ShortRateModel | None,
        time_steps_or_grid: int | TimeGrid,
        term_structure: YieldTermStructure | None = None,
    ) -> None:
        super().__init__(CallableBondArguments(), CallableBondResults(), model, time_steps_or_grid)
        self._term_structure: YieldTermStructure | None = term_structure
        observe(self, term_structure)

    def calculate(self) -> None:
        # C++ parity: treecallablebondengine.cpp:47-93, with the spread of the arguments.
        results = self._results
        results.reset()
        args = self._arguments
        model = self._model
        qassert.require(model is not None, "no model specified")

        discount_curve = (
            cast("YieldTermStructure", model.term_structure)
            if isinstance(model, TermStructureConsistentModelLike)
            else self._term_structure
        )
        if discount_curve is None:
            qassert.fail("empty Handle cannot be dereferenced")

        callable_bond = DiscretizedCallableFixedRateBond(args, discount_curve)
        lattice = self._lattice
        if lattice is None:
            lattice = self._build_lattice(
                TimeGrid.with_mandatory_and_steps(callable_bond.mandatory_times(), self._time_steps)
            )

        if args.spread != 0.0:
            if not isinstance(lattice, ShortRateTree):
                qassert.fail("Spread is not supported for trees other than OneFactorModel")
            lattice.set_spread(args.spread)

        reference_date = discount_curve.reference_date()
        day_counter = discount_curve.day_counter()
        redemption_time = day_counter.year_fraction(reference_date, args.redemption_date)

        callable_bond.initialize(lattice, redemption_time)
        callable_bond.rollback(0.0)

        results.value = callable_bond.present_value()
        d = discount_curve.discount(args.settlement_date)
        results.settlement_value = results.value / d


class TreeCallableZeroCouponBondEngine(TreeCallableFixedRateBondEngine):
    """Numerical-lattice callable zero-coupon bond engine.

    # C++ parity: ``class TreeCallableZeroCouponBondEngine``
    # (treecallablebondengine.hpp:61-86) — identical behaviour, distinct type.
    """


__all__ = [
    "TreeCallableFixedRateBondEngine",
    "TreeCallableZeroCouponBondEngine",
]
