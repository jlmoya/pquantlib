"""The functions of ``std::complex`` that Python computes with other formulas.

Python's quotient, logarithm, square root and power of complex numbers differ from those of C++ in the last bits,
which a difference of large terms or a sum over a grid amplifies. On macOS the functions here give the numbers of
libc++. On Linux, Python's quotient is the one of GCC, and the other functions are those of Python.

``cmath.exp`` and the product need no function: they are the same on both sides.
"""

from __future__ import annotations

import cmath
import math
import sys

from pquantlib.math import ieee

_LIBCXX = sys.platform == "darwin"


def divide(z: complex, w: complex) -> complex:
    """``z / w`` for a complex ``w``."""
    m = max(abs(w.real), abs(w.imag))
    if not _LIBCXX or m == 0.0 or not math.isfinite(m):
        return z / w
    # __divdc3 of compiler-rt, where the first product of each sum is not rounded
    n = 1 - math.frexp(m)[1]
    a, b = z.real, z.imag
    c, d = math.ldexp(w.real, n), math.ldexp(w.imag, n)
    try:
        norm = math.fma(c, c, d * d)
        return complex(
            math.ldexp(math.fma(a, c, b * d) / norm, n), math.ldexp(math.fma(b, c, -(a * d)) / norm, n)
        )
    except (OverflowError, ValueError):  # an infinite z or a quotient that is too large
        return z / w


def log(z: complex) -> complex:
    """``std::log``."""
    return complex(ieee.log(abs(z)), cmath.phase(z)) if _LIBCXX else cmath.log(z)


def sqrt(z: complex) -> complex:
    """``std::sqrt``."""
    if not _LIBCXX or not cmath.isfinite(z):
        return cmath.sqrt(z)
    return cmath.rect(math.sqrt(abs(z)), cmath.phase(z) / 2)


def power(z: complex, w: complex) -> complex:
    """``std::pow`` if one of the arguments is complex."""
    if not _LIBCXX or z == 0:
        return z**w
    return cmath.exp(complex(w) * log(complex(z)))
