"""TreeSwaptionEngine — numerical lattice engine for swaptions.

# C++ parity: ql/pricingengines/swaption/treeswaptionengine.{hpp,cpp} (v1.44.1).

The curve of a term-structure consistent model comes before the one given to
the engine. The swaption is set up at its last exercise date and rolled back to
the first one that is not in the past.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.instruments.swaption import (
    SettlementMethod,
    SwaptionArguments,
    SwaptionResults,
)
from pquantlib.methods.lattices.discretized_swaption import DiscretizedSwaption
from pquantlib.pricingengines.lattice_short_rate_model_engine import LatticeShortRateModelEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import (
    TermStructureConsistentModelLike,
)
from pquantlib.time.time_grid import TimeGrid

if TYPE_CHECKING:
    from pquantlib.models.model import ShortRateModel
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class TreeSwaptionEngine(LatticeShortRateModelEngine[SwaptionArguments, SwaptionResults]):
    """Numerical-lattice swaption engine.

    # C++ parity: ``class TreeSwaptionEngine``
    # (treeswaptionengine.hpp:44-67, treeswaptionengine.cpp:25-96).
    """

    def __init__(
        self,
        model: ShortRateModel | None,
        time_steps_or_grid: int | TimeGrid,
        term_structure: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(SwaptionArguments(), SwaptionResults(), model, time_steps_or_grid)
        self._term_structure: YieldTermStructureProtocol | None = term_structure
        # The protocol does not declare ``register_with``.
        register = getattr(term_structure, "register_with", None)
        if register is not None:
            register(self)

    def calculate(self) -> None:
        # # C++ parity: treeswaptionengine.cpp:51-95.
        args = self._arguments
        results = self._results
        results.reset()

        qassert.require(
            args.settlement_method != SettlementMethod.ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with TreeSwaptionEngine",
        )
        model = self._model
        qassert.require(model is not None, "no model specified")
        ts = (
            model.term_structure
            if isinstance(model, TermStructureConsistentModelLike)
            else self._term_structure
        )
        qassert.require(ts is not None, "empty Handle cannot be dereferenced")
        assert ts is not None
        ref_date = ts.reference_date()
        dc = ts.day_counter()

        swaption = DiscretizedSwaption(args, ref_date, dc)
        lattice = self._lattice
        if lattice is None:
            lattice = self._build_lattice(
                TimeGrid.with_mandatory_and_steps(swaption.mandatory_times(), self._time_steps)
            )

        assert args.exercise is not None
        stopping_times = [dc.year_fraction(ref_date, d) for d in args.exercise.dates()]
        swaption.initialize(lattice, stopping_times[-1])
        swaption.rollback(next(t for t in stopping_times if t >= 0.0))

        results.value = swaption.present_value()


__all__ = ["TreeSwaptionEngine"]
