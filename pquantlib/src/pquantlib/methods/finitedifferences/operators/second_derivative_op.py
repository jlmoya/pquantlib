"""SecondDerivativeOp — central second-derivative banded operator.

# C++ parity: ql/methods/finitedifferences/operators/secondderivativeop.{hpp,cpp}
# (v1.42.1).

On a non-uniform grid with backward step ``hm`` and forward step
``hp`` at the interior, the central second-derivative stencil is::

    lower =  2 / (hm * (hm + hp))
    diag  = -2 / (hm * hp)
    upper =  2 / (hp * (hm + hp))

At the boundaries (coord = 0 or coord = dim - 1) the stencil is
*zero everywhere* — Dirichlet boundary handling is delegated to the
caller (i.e. the BSM operator builds the boundary in via the drift
+ rate terms, and the no-arbitrage tails decay).
"""

from __future__ import annotations

from typing import final

import numpy as np

from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.triple_band_linear_op import (
    TripleBandLinearOp,
)


@final
class SecondDerivativeOp(TripleBandLinearOp):
    """Central second-derivative operator (zero at boundaries).

    # C++ parity: ``class SecondDerivativeOp : public TripleBandLinearOp``.
    """

    def __init__(self, direction: int, mesher: FdmMesher) -> None:
        super().__init__(direction, mesher)
        layout = mesher.layout()
        coordinates = layout.coordinates(direction)
        hm, hp = mesher.steps(direction)
        with np.errstate(divide="ignore", invalid="ignore"):
            self._lower = 2.0 / (hm * (hm + hp))
            self._diag = -2.0 / (hm * hp)
            self._upper = 2.0 / (hp * (hm + hp))
        boundary = (coordinates == 0) | (coordinates == layout.dim()[direction] - 1)
        for band in (self._lower, self._diag, self._upper):
            band[boundary] = 0.0


__all__ = ["SecondDerivativeOp"]
