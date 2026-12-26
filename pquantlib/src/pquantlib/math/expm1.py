"""``expm1`` and ``log1p`` of complex numbers.

# C++ parity: ql/math/expm1.{hpp,cpp} (v1.44.1). For real numbers there are ``ieee.expm1`` and ``ieee.log1p``.
"""

from __future__ import annotations

import cmath

from pquantlib.math import ieee
from pquantlib.math.constants import QL_MAX_REAL

# cmath.exp rescales the exponential above this point.
_LOG_LARGE = ieee.log(QL_MAX_REAL / 4.0)


def expm1(z: complex) -> complex:
    """``exp(z) - 1`` without cancellation for small ``|z|``."""
    # v1.44.1 expm1.cpp:38: std::exp projects the possibly infinite radius
    # onto the axes, even when the scaled components would both be finite.
    if z.real > _LOG_LARGE:
        return cmath.rect(ieee.exp(z.real), z.imag) - 1.0
    if abs(z) < 1.0:
        a, b = z.real, z.imag
        exp_1 = ieee.expm1(a)
        s = ieee.sin(0.5 * b)
        cos_1 = -2 * s * s
        return complex(exp_1 * cos_1 + exp_1 + cos_1, ieee.sin(b) * ieee.exp(a))
    return cmath.exp(z) - (1.0 + 0j)


def log1p(z: complex) -> complex:
    """``log(1 + z)`` without cancellation for small ``|z|``."""
    a, b = z.real, z.imag
    if abs(a) < 0.5 and abs(b) < 0.5:
        return complex(0.5 * ieee.log1p(a * a + 2 * a + b * b), cmath.phase(1.0 + z))
    if a == -1.0 and b == 0.0:
        return complex(ieee.log(0.0), b)
    return cmath.log(1.0 + z)


__all__ = ["expm1", "log1p"]
