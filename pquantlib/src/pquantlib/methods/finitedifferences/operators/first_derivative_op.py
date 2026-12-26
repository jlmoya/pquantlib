"""FirstDerivativeOp — central first-derivative banded operator.

# C++ parity: ql/methods/finitedifferences/operators/firstderivativeop.{hpp,cpp}
# (v1.42.1).

On a non-uniform grid with backward step ``hm`` and forward step
``hp`` at the interior, the central first-derivative stencil is::

    lower = -hp / (hm * (hm + hp))
    diag  = (hp - hm) / (hm * hp)
    upper = hm / (hp * (hm + hp))

At the first node (coord=0 along the direction) an *upwinding* (one-sided
forward) stencil is used::

    lower = 0
    diag  = -1/hp
    upper = 1/hp

At the last node, a *downwinding* (one-sided backward) stencil::

    lower = -1/hm
    diag  = 1/hm
    upper = 0
"""

from __future__ import annotations

from typing import final

import numpy as np

from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.triple_band_linear_op import (
    TripleBandLinearOp,
)


@final
class FirstDerivativeOp(TripleBandLinearOp):
    """Central first-derivative operator (with one-sided boundaries).

    # C++ parity: ``class FirstDerivativeOp : public TripleBandLinearOp``.
    """

    def __init__(self, direction: int, mesher: FdmMesher) -> None:
        super().__init__(direction, mesher)
        layout = mesher.layout()
        coordinates = layout.coordinates(direction)
        hm, hp = mesher.steps(direction)

        with np.errstate(divide="ignore", invalid="ignore"):
            self._lower = -hp / (hm * (hm + hp))
            self._diag = (hp - hm) / (hm * hp)
            self._upper = hm / (hp * (hm + hp))

        # Downwinding (backward) stencil at the upper boundary.
        last = coordinates == layout.dim()[direction] - 1
        self._diag[last] = 1.0 / hm[last]
        self._lower[last] = -self._diag[last]
        self._upper[last] = 0.0

        # Upwinding (forward) stencil at the lower boundary.
        first = coordinates == 0
        self._lower[first] = 0.0
        self._upper[first] = 1.0 / hp[first]
        self._diag[first] = -self._upper[first]


__all__ = ["FirstDerivativeOp"]
