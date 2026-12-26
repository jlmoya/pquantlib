"""FdmMesherComposite — multi-D mesher built from per-axis ``Fdm1dMesher`` instances.

# C++ parity: ql/methods/finitedifferences/meshers/fdmmeshercomposite.{hpp,cpp}
# (v1.42.1).

A single-direction composite wraps a 1-D mesher into the ``FdmMesher``
shape the operators expect; the two- and three-direction forms carry
the Heston, Bates, G2, CIR and Heston-Hull-White meshes.
"""

from __future__ import annotations

from typing import final

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.fdm_1d_mesher import Fdm1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpIterator,
    FdmLinearOpLayout,
)


@final
class FdmMesherComposite(FdmMesher):
    """Multi-D mesher made of per-direction 1-D meshers.

    # C++ parity: ``class FdmMesherComposite : public FdmMesher``.
    """

    def __init__(self, *meshers: Fdm1dMesher) -> None:
        qassert.require(len(meshers) > 0, "at least one 1d mesher required")
        dim = tuple(m.size() for m in meshers)
        layout = FdmLinearOpLayout(dim)
        super().__init__(layout)
        self._meshers: tuple[Fdm1dMesher, ...] = meshers

    def get_fdm_1d_meshers(self) -> tuple[Fdm1dMesher, ...]:
        return self._meshers

    def dplus(self, iterator: FdmLinearOpIterator, direction: int) -> float:
        return self._meshers[direction].dplus(iterator.coordinates[direction])

    def dminus(self, iterator: FdmLinearOpIterator, direction: int) -> float:
        return self._meshers[direction].dminus(iterator.coordinates[direction])

    def location(self, iterator: FdmLinearOpIterator, direction: int) -> float:
        return self._meshers[direction].location(iterator.coordinates[direction])

    def locations(self, direction: int) -> Array:
        return self._meshers[direction].locations()[self._layout.coordinates(direction)]

    def steps(self, direction: int) -> tuple[Array, Array]:
        dminus, dplus = self._meshers[direction].steps()
        coordinates = self._layout.coordinates(direction)
        return dminus[coordinates], dplus[coordinates]


__all__ = ["FdmMesherComposite"]
