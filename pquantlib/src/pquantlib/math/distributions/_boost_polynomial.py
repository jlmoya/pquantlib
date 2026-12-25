# (C) Copyright John Maddock 2007.
#
# Python port of evaluate_polynomial and evaluate_rational in Boost.Math (boost/math/tools/rational.hpp and
# detail/polynomial_horner3_*.hpp, detail/rational_horner3_13.hpp).
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Polynomials in Boost's order of operations, on which their last bits depend."""

from __future__ import annotations

from collections.abc import Sequence


def polynomial(a: Sequence[float], x: float) -> float:
    """``a[0] + a[1] x + a[2] x^2 + ...``."""
    n = len(a)
    if n < 5:
        total = a[-1]
        for i in range(n - 2, -1, -1):
            total = total * x + a[i]
        return total
    return _even_odd(a, x, x * x)


def rational(a: Sequence[float], b: Sequence[float], x: float) -> float:
    """Ratio of two polynomials of 13 terms each."""
    if -1.0 <= x <= 1.0:
        x2 = x * x
        return _even_odd(a, x, x2) / _even_odd(b, x, x2)
    z = 1.0 / x
    z2 = 1.0 / (x * x)
    return _even_odd(a[::-1], z, z2) / _even_odd(b[::-1], z, z2)


def _even_odd(a: Sequence[float], x: float, x2: float) -> float:
    top = len(a) - 1
    first = a[top]
    second = a[top - 1]
    for i in range(top - 2, -1, -2):
        first = first * x2 + a[i]
    for i in range(top - 3, -1, -2):
        second = second * x2 + a[i]
    return first + second * x if top % 2 == 0 else first * x + second


__all__ = ["polynomial", "rational"]
