"""Brent's minimization of a function of one variable, as in Boost.

# C++ parity: ``boost::math::tools::brent_find_minima`` (boost/math/tools/minima.hpp), which QuantLib calls directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

# Boost writes the golden ratio as a float literal, 0.3819660f.
_GOLDEN: Final[float] = 0.38196599483489990234375


def brent_find_minima(
    f: Callable[[float], float], lower: float, upper: float, bits: int
) -> tuple[float, float]:
    """The position of a minimum of ``f`` in ``[lower, upper]``, and the value there.

    ``bits`` is the wanted precision. More than half of the bits of a double make no sense, so 26 is the most.
    """
    tolerance = math.ldexp(1.0, 1 - min(26, bits))

    x = w = v = upper  # the best point, the second best, and the second best before that
    fx = fw = fv = f(x)
    step = previous_step = 0.0

    while True:
        mid = (lower + upper) / 2.0
        fract1 = tolerance * abs(x) + tolerance / 4.0
        fract2 = 2.0 * fract1
        if abs(x - mid) <= fract2 - (upper - lower) / 2.0:
            return x, fx

        golden_section = True
        if abs(previous_step) > fract1:
            # Try a parabola through the three points.
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            before, previous_step = previous_step, step
            if not (abs(p) >= abs(q * before / 2.0) or p <= q * (lower - x) or p >= q * (upper - x)):
                golden_section = False
                step = p / q
                u = x + step
                if u - lower < fract2 or upper - u < fract2:
                    step = -fract1 if mid - x < 0.0 else fract1
        if golden_section:
            previous_step = lower - x if x >= mid else upper - x
            step = _GOLDEN * previous_step

        # Move at least by the accuracy that is asked for.
        u = x + (step if abs(step) >= fract1 else fract1 if step > 0.0 else -fract1)
        fu = f(u)
        if fu <= fx:
            if u >= x:
                lower = x
            else:
                upper = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                lower = u
            else:
                upper = u
            if fu <= fw or w == x:
                v, w = w, u
                fv, fw = fw, fu
            elif fu <= fv or v in (x, w):
                v, fv = u, fu


__all__ = ["brent_find_minima"]
