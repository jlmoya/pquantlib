"""TreeCapFloorEngine — numerical lattice engine for caps and floors.

# C++ parity: ql/pricingengines/capfloor/treecapfloorengine.{hpp,cpp} (v1.44.1).

The curve of a term-structure consistent model comes before the one given to
the engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.instruments.cap_floor import CapFloorArguments, CapFloorResults
from pquantlib.methods.lattices.discretized_cap_floor import DiscretizedCapFloor
from pquantlib.pricingengines.lattice_short_rate_model_engine import LatticeShortRateModelEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import (
    TermStructureConsistentModelLike,
)
from pquantlib.time.time_grid import TimeGrid

if TYPE_CHECKING:
    from pquantlib.models.model import ShortRateModel
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class TreeCapFloorEngine(LatticeShortRateModelEngine[CapFloorArguments, CapFloorResults]):
    """Numerical-lattice cap/floor engine.

    # C++ parity: ``class TreeCapFloorEngine`` (treecapfloorengine.{hpp,cpp}).
    """

    def __init__(
        self,
        model: ShortRateModel | None,
        time_steps_or_grid: int | TimeGrid,
        term_structure: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(CapFloorArguments(), CapFloorResults(), model, time_steps_or_grid)
        self._term_structure: YieldTermStructureProtocol | None = term_structure
        # The protocol does not declare ``register_with``.
        register = getattr(term_structure, "register_with", None)
        if register is not None:
            register(self)

    def calculate(self) -> None:
        # # C++ parity: treecapfloorengine.cpp:43-79.
        args = self._arguments
        results = self._results
        results.reset()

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

        capfloor = DiscretizedCapFloor(args, ref_date, dc)
        lattice = self._lattice
        if lattice is None:
            lattice = self._build_lattice(
                TimeGrid.with_mandatory_and_steps(capfloor.mandatory_times(), self._time_steps)
            )

        capfloor.initialize(lattice, dc.year_fraction(ref_date, args.end_dates[-1]))
        capfloor.rollback(dc.year_fraction(ref_date, args.start_dates[0]))

        results.value = capfloor.present_value()


__all__ = ["TreeCapFloorEngine"]
