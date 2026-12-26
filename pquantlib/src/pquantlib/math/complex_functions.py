"""The functions of ``std::complex`` that Python computes with other formulas.

Python's quotient, logarithm, square root and power of complex numbers differ from those of C++ in the last bits,
which a difference of large terms or a sum over a grid amplifies. On macOS the functions here give the numbers of
libc++. On Linux the quotient is the one of libgcc, and the other functions are those of Python.

Both quotients take the products in a sum without rounding, as the C++ libraries do on processors that can.

``cmath.exp`` and the product need no function: they are the same on both sides.
"""

from __future__ import annotations

import cmath
import math
import sys

import numpy as np

from pquantlib.math import ieee
from pquantlib.math.array import Array

_LIBCXX = sys.platform == "darwin"


def divide(z: complex, w: complex) -> complex:
    """``z / w`` for a complex ``w``."""
    a, b, c, d = z.real, z.imag, w.real, w.imag
    m = max(abs(c), abs(d))
    if m == 0.0 or not math.isfinite(m):
        return z / w
    fma = math.fma
    try:
        if _LIBCXX:  # __divdc3 of compiler-rt
            n = 1 - math.frexp(m)[1]
            c, d = math.ldexp(c, n), math.ldexp(d, n)
            norm = fma(c, c, d * d)
            return complex(math.ldexp(fma(a, c, b * d) / norm, n), math.ldexp(fma(b, c, -(a * d)) / norm, n))
        # __divdc3 of libgcc
        if abs(c) < abs(d):
            ratio = c / d
            norm = fma(c, ratio, d)
            return complex(fma(a, ratio, b) / norm, fma(b, ratio, -a) / norm)
        ratio = d / c
        norm = fma(d, ratio, c)
        return complex(fma(b, ratio, a) / norm, fma(-a, ratio, b) / norm)
    except (OverflowError, ValueError):  # an infinite z or a quotient that is too large
        return z / w


def _fma(a: Array, b: Array, c: Array) -> Array:
    """``a * b + c`` with one rounding. The error of the product and the one of the sum are added at the end."""
    product = a * b
    x, y = 134217729.0 * a, 134217729.0 * b
    a1, b1 = x - (x - a), y - (y - b)
    a2, b2 = a - a1, b - b1
    error = ((a1 * b1 - product) + a1 * b2 + a2 * b1) + a2 * b2
    total = product + c
    z = total - product
    return total + (((product - (total - z)) + (c - z)) + error)


def divide_arrays(a: Array, b: Array, c: Array, d: Array) -> tuple[Array, Array]:
    """The real and the imaginary parts of ``(a + bi) / (c + di)``, as :func:`divide` gives them."""
    if _LIBCXX:
        norm = _fma(c, c, d * d)
        return _fma(a, c, b * d) / norm, _fma(b, c, -(a * d)) / norm
    swap = np.abs(c) < np.abs(d)
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    c, d = np.where(swap, d, c), np.where(swap, c, d)
    ratio = d / c
    norm = _fma(d, ratio, c)
    im = _fma(-a, ratio, b) / norm
    return _fma(b, ratio, a) / norm, np.where(swap, -im, im)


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
