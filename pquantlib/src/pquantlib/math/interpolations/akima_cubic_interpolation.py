"""Akima cubic interpolation.

# C++ parity: ql/math/interpolations/cubicinterpolation.hpp
#             ``class AkimaCubicInterpolation`` (v1.43).

``AkimaCubicInterpolation`` is one line of C++: ``CubicInterpolation`` with
``DerivativeApprox::Akima``, ``monotonic = false`` and a natural (second
derivative = 0) condition at both ends. This module is that line.

``scipy.interpolate.Akima1DInterpolator`` has the same slopes
in the *interior* but not at the ends — QuantLib uses its own
non-standard endpoint expressions built from products like
``2*S[0]*S[1]`` and ``4*S[0]^2*S[1]`` (cubicinterpolation.hpp:613-629),
which are not Akima's reflection rule and are not even dimensionally
consistent. Those four slopes (``tmp[0]``, ``tmp[1]``, ``tmp[n-2]``,
``tmp[n-1]``) drive the first two and last two intervals, so the
disagreement was never confined to the boundary: on ``y = x^2`` over
``x = 0..4`` C++ produces a pillar slope of ``2.25`` at ``x = 0`` where
scipy — and calculus — give ``0``.
"""

from __future__ import annotations

from typing import final

from pquantlib.math.array import Array
from pquantlib.math.interpolations.cubic_interpolation import (
    BoundaryCondition,
    CubicInterpolation,
    DerivativeApprox,
)


@final
class AkimaCubicInterpolation(CubicInterpolation):
    """Akima slopes, natural BCs, unfiltered.

    # C++ parity: ``AkimaCubicInterpolation`` (cubicinterpolation.hpp:260-271).

    Requires at least four points — the slope stencil reads ``S[2]`` and
    ``S[n-4]`` (C++ ``QL_REQUIRE`` at cubicinterpolation.hpp:403-407).
    """

    def __init__(self, x_seq: Array, y_seq: Array) -> None:
        super().__init__(
            x_seq,
            y_seq,
            DerivativeApprox.Akima,
            False,
            BoundaryCondition.SecondDerivative,
            0.0,
            BoundaryCondition.SecondDerivative,
            0.0,
        )


__all__ = ["AkimaCubicInterpolation"]
