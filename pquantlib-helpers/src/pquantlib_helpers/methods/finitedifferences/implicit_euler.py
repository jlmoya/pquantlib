"""ImplicitEuler — theta=1 specialisation of MixedScheme.

# Retired-API compat layer — see package docstring.

Java parity: ``org.jquantlib.methods.finitedifferences.ImplicitEuler``.
C++ parity: ``ql/methods/finitedifferences/impliciteuler.hpp`` (v1.44.1,
``[[deprecated]]``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib_helpers.methods.finitedifferences.mixed_scheme import MixedScheme

if TYPE_CHECKING:
    from pquantlib_helpers.methods.finitedifferences.mixed_scheme import (
        BoundaryCondition,
    )
    from pquantlib_helpers.methods.finitedifferences.tridiagonal_operator import (
        TridiagonalOperator,
    )


class ImplicitEuler(MixedScheme):
    """Fully-implicit Euler scheme (``theta = 1``)."""

    def __init__(
        self,
        op: TridiagonalOperator,
        bcs: list[BoundaryCondition] | None = None,
    ) -> None:
        """Build a backward-Euler evolver around ``op``."""
        super().__init__(op, 1.0, bcs)


__all__ = ["ImplicitEuler"]
