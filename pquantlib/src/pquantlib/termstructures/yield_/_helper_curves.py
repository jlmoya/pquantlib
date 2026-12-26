"""Curve links shared by a rate helper and its instruments."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure, linked

if TYPE_CHECKING:
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.termstructures.yield_term_structure import YieldTermStructure


def link_curves(
    curve: YieldTermStructureProtocol,
    forecast: RelinkableYieldTermStructure,
    discount: RelinkableYieldTermStructure | None = None,
    external: YieldTermStructureProtocol | None = None,
) -> None:
    """Link without observing bootstrap iterations, which would feed back into the curve.

    The discount link takes the current target of the external handle, not the handle
    itself. A later change of target takes effect at the next set_term_structure.
    # C++ parity: ql/termstructures/yield/ratehelpers.cpp:616-630 (v1.44.1).
    """
    forecast.link_to(cast("YieldTermStructure", curve), register_as_observer=False)
    if discount is not None:
        target = linked(external)
        if isinstance(target, RelinkableYieldTermStructure):
            target = target.current_link()
        discount.link_to(cast("YieldTermStructure", curve if target is None else target), register_as_observer=False)
