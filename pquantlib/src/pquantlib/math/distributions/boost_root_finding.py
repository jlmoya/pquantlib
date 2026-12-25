# (C) Copyright John Maddock 2006, 2008.
# (C) Copyright Matt Borland 2024.
#
# Python port of bracket_and_solve_root and toms748_solve in Boost.Math (boost/math/tools/toms748_solve.hpp), of
# halley_iterate (boost/math/tools/roots.hpp) and of boost/math/distributions/detail/generic_quantile.hpp.
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's root finders, and its quantile of a distribution that has none in closed form.

Near a probability of one the rounding of the distribution function decides which argument is the root, so the port
takes the same steps as Boost.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import Final

from pquantlib import qassert

type _Function = Callable[[float], float]
type _WithDerivatives = Callable[[float], tuple[float, float, float]]

_EPSILON: Final = sys.float_info.epsilon
_MIN_NORMAL: Final = sys.float_info.min
_MAX: Final = sys.float_info.max
# eps_tolerance for three binary digits less than a double has
_TOLERANCE: Final = 2.0**-49
_MAX_ITERATIONS: Final = 200
# float constants, which Boost widens to double
_FLOAT_0_9: Final = 0.8999999761581421
_FLOAT_0_99: Final = 0.9900000095367432


def generic_quantile(cdf: _Function, p: float, guess: float) -> float:
    """The x > 0 for which the increasing function ``cdf`` is p."""
    a, b = _bracket_and_solve_root(lambda x: cdf(x) - p, guess)
    return a + (b - a) / 2.0


def _sign(x: float) -> int:
    return (x > 0.0) - (x < 0.0)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOLERANCE * min(abs(a), abs(b))


def _bracket_and_solve_root(f: _Function, guess: float) -> tuple[float, float]:
    """For an increasing function and a positive guess."""
    a = b = guess
    fa = fb = f(a)
    factor = 2.0
    step = 32
    count = _MAX_ITERATIONS - 1
    upwards = fa < 0.0
    while _sign(fb) == _sign(fa):
        if not upwards and abs(a) < _MIN_NORMAL:
            return 0.0, a
        qassert.require(count > 0, f"Unable to bracket root, last nearest value was {b if upwards else a:g}")
        # a bad guess needs growing steps
        if (_MAX_ITERATIONS - count) % step == 0:
            factor *= 2.0
            if step > 1:
                step //= 2
        if upwards:
            a, fa = b, fb
            b *= factor
            fb = f(b)
        else:
            b, fb = a, fa
            a /= factor
            fa = f(a)
        count -= 1
    return _toms748(f, a, b, fa, fb, count)


class _Bracket:
    """An interval with a change of sign, and the point removed from it last."""

    __slots__ = ("a", "b", "d", "f", "fa", "fb", "fd")

    def __init__(self, f: _Function, a: float, b: float, fa: float, fb: float) -> None:
        self.f: _Function = f
        self.a: float = a
        self.b: float = b
        self.d: float = 0.0
        self.fa: float = fa
        self.fb: float = fb
        self.fd: float = 1.0e5

    def done(self) -> bool:
        return self.fa == 0.0 or _close(self.a, self.b)

    def cut(self, c: float) -> None:
        """Shrink the interval at c, or close to it if c is too near one end."""
        a, b = self.a, self.b
        tolerance = 2.0 * _EPSILON
        if b - a < 2.0 * tolerance * a:
            c = a + (b - a) / 2.0
        elif c <= a + abs(a) * tolerance:
            c = a + abs(a) * tolerance
        elif c >= b - abs(b) * tolerance:
            c = b - abs(b) * tolerance
        fc = self.f(c)
        if fc == 0.0:
            self.a, self.fa, self.d, self.fd = c, 0.0, 0.0, 0.0
        elif _sign(self.fa) * _sign(fc) < 0:
            self.d, self.fd, self.b, self.fb = b, self.fb, c, fc
        else:
            self.d, self.fd, self.a, self.fa = a, self.fa, c, fc

    def secant(self) -> float:
        a, b, fa, fb = self.a, self.b, self.fa, self.fb
        tolerance = 5.0 * _EPSILON
        c = a - (fa / (fb - fa)) * (b - a)
        if c <= a + abs(a) * tolerance or c >= b - abs(b) * tolerance:
            return (a + b) / 2.0
        return c

    def quadratic(self, newton_steps: int) -> float:
        a, b, d, fa, fb, fd = self.a, self.b, self.d, self.fa, self.fb, self.fd
        slope = _safe_div(fb - fa, b - a, _MAX)
        curvature = _safe_div(_safe_div(fd - fb, d - b, _MAX) - slope, d - a, 0.0)
        if curvature == 0.0:
            return self.secant()
        c = a if _sign(curvature) * _sign(fa) > 0 else b
        for _ in range(newton_steps):
            c -= _safe_div(
                fa + (slope + curvature * (c - b)) * (c - a),
                slope + curvature * (2.0 * c - a - b),
                1.0 + c - a,
            )
        return self.secant() if c <= a or c >= b else c

    def cubic(self, e: float, fe: float, newton_steps: int) -> float:
        """Inverse cubic interpolation, or quadratic where two function values are equal."""
        a, b, d, fa, fb, fd = self.a, self.b, self.d, self.fa, self.fb, self.fd
        values = (fa, fb, fd, fe)
        if any(abs(values[i] - values[j]) < 32.0 * _MIN_NORMAL for i in range(4) for j in range(i + 1, 4)):
            return self.quadratic(newton_steps)
        q11 = (d - e) * fd / (fe - fd)
        q21 = (b - d) * fb / (fd - fb)
        q31 = (a - b) * fa / (fb - fa)
        d21 = (b - d) * fd / (fd - fb)
        d31 = (a - b) * fb / (fb - fa)
        q22 = (d21 - q11) * fb / (fe - fb)
        q32 = (d31 - q21) * fa / (fd - fa)
        d32 = (d31 - q21) * fd / (fd - fa)
        q33 = (d32 - q22) * fa / (fe - fa)
        c = q31 + q32 + q33 + a
        return self.quadratic(3) if c <= a or c >= b else c


def _safe_div(numerator: float, denominator: float, instead: float) -> float:
    if abs(denominator) < 1.0 and abs(denominator * _MAX) <= abs(numerator):
        return instead
    return numerator / denominator


def _toms748(f: _Function, a: float, b: float, fa: float, fb: float, count: int) -> tuple[float, float]:
    if fb == 0.0:
        return b, b
    s = _Bracket(f, a, b, fa, fb)
    e = fe = 1.0e5
    # at most four evaluations in one pass of the loop below
    steps = iter(range(count))

    def cut(c: float) -> bool:
        """Shrink the interval; true if that was the last step."""
        qassert.require(next(steps, None) is not None, "Unable to locate solution in a reasonable time")
        s.cut(c)
        return s.done()

    finished = s.done() or cut(s.secant())
    if not finished:
        c = s.quadratic(2)
        e, fe = s.d, s.fd
        finished = cut(c)
    while not finished:
        width = s.b - s.a
        c = s.cubic(e, fe, 2)
        e, fe = s.d, s.fd
        if cut(c) or cut(s.cubic(e, fe, 3)):
            break
        # a secant step of double length
        u, fu = (s.a, s.fa) if abs(s.fa) < abs(s.fb) else (s.b, s.fb)
        c = u - 2.0 * (fu / (s.fb - s.fa)) * (s.b - s.a)
        if abs(c - u) > (s.b - s.a) / 2.0:
            c = s.a + (s.b - s.a) / 2.0
        e, fe = s.d, s.fd
        if cut(c):
            break
        if s.b - s.a >= 0.5 * width:
            # too slow, so bisect
            e, fe = s.d, s.fd
            finished = cut(s.a + (s.b - s.a) / 2.0)
    if s.fa == 0.0:
        return s.a, s.a
    if s.fb == 0.0:
        return s.b, s.b
    return s.a, s.b

def halley_iterate(f: _WithDerivatives, guess: float, low: float, high: float, digits: int) -> float:
    """A root of f between ``low`` and ``high`` by Halley's method. f returns its value and two derivatives."""
    bracket = _Range(low, high, _MAX_ITERATIONS)
    result = guess
    factor = math.ldexp(1.0, 1 - digits)
    delta = delta1 = max(10000000.0 * guess, 10000000.0)
    f0 = 0.0
    at_high = at_low = 0.0
    small_step_taken = False
    while True:
        last_f0 = f0
        delta2 = delta1
        delta1 = delta
        f0, f1, f2 = f(result)
        bracket.count -= 1
        if f0 == 0.0:
            break
        delta = (
            _without_derivative(f, last_f0, f0, delta, result, bracket)
            if f1 == 0.0
            else _halley_step(f0, f1, f2, result)
        )
        previous_is_large = abs(delta2) > 1.0 or abs(_MAX * delta2) > abs(delta)
        convergence = abs(delta / delta2) if previous_is_large else _MAX
        if 0.8 < convergence < 2.0:
            # the last two steps did not converge
            delta = _step_without_convergence(f, result, f0, delta, bracket)
            delta1 = delta * 3.0
        guess = result
        result -= delta
        if result < bracket.low or result > bracket.high:
            up = result > bracket.high
            bound = bracket.high if up else bracket.low
            if not small_step_taken and bound != 0.0 and 1.0 / 3.0 < result / bound < 3.0:
                delta = _FLOAT_0_99 * (guess - bound)
                result = guess - delta
                small_step_taken = True
            else:
                if math.nextafter(bracket.low, bracket.high) >= bracket.high:
                    return (bracket.low + bracket.high) / 2.0
                delta = _towards(f, guess, f0, bracket, up=up)
                lowest = math.nextafter(bracket.low, math.inf)
                result = min(max(guess - delta, lowest), math.nextafter(bracket.high, -math.inf))
                # Boost leaves its loop here only if the tolerance is met, as at the end of a normal step
                if bracket.count > 0 and abs(result * factor) < abs(delta):
                    continue
                break
        if delta > 0.0:
            bracket.high = guess
            at_high = f0
        else:
            bracket.low = guess
            at_low = f0
        qassert.require(at_high * at_low <= 0.0, f"There appears to be no root to be found near {guess:g}")
        if bracket.count <= 0 or abs(result * factor) >= abs(delta):
            break
    return result


class _Range:
    """The limits of the search and the number of function calls that are left."""

    __slots__ = ("count", "high", "low")

    def __init__(self, low: float, high: float, count: int) -> None:
        self.low: float = low
        self.high: float = high
        self.count: int = count


def _halley_step(f0: float, f1: float, f2: float, x: float) -> float:
    if f2 == 0.0:
        return f0 / f1
    denominator = 2.0 * f0
    numerator = 2.0 * f1 - f0 * (f2 / f1)
    if abs(numerator) < 1.0 and abs(denominator) >= abs(numerator) * _MAX:
        delta = f0 / f1
    else:
        delta = denominator / numerator
    if delta * f1 / f0 < 0.0:
        # Newton's and Halley's method disagree about the direction; Newton is right
        delta = f0 / f1
        if abs(delta) > 2.0 * abs(x):
            delta = math.copysign(2.0 * abs(x), delta)
    return delta


def _step_without_convergence(f: _WithDerivatives, x: float, f0: float, delta: float, bracket: _Range) -> float:
    low, high = bracket.low, bracket.high
    if abs(1000.0 * low) < abs(high) if abs(low) < 1.0 else abs(high / low) > 1000.0:
        return _towards(f, x, f0, bracket, up=delta <= 0.0)
    delta = (x - low) / 2.0 if delta > 0.0 else (x - high) / 2.0
    return math.copysign(abs(x) * _FLOAT_0_9, delta) if x != 0.0 and abs(delta) > x else delta


def _without_derivative(
    f: _WithDerivatives, last_f0: float, f0: float, delta: float, x: float, bracket: _Range
) -> float:
    if last_f0 == 0.0:
        # the first iteration: take one of the limits as the one before
        guess = bracket.high if x == bracket.low else bracket.low
        last_f0 = f(guess)[0]
        delta = guess - x
    crossed = _sign(last_f0) * _sign(f0) < 0
    return (x - bracket.low) / 2.0 if (delta < 0.0) == crossed else (x - bracket.high) / 2.0


def _towards(f: _WithDerivatives, guess: float, f0: float, bracket: _Range, *, up: bool) -> float:
    """Growing steps from the guess to one of the limits until f changes its sign; returns the step to the middle."""
    if bracket.count < 2:
        return guess - (bracket.high + bracket.low) / 2.0
    start = guess
    exponent = abs(math.frexp(bracket.high / guess if up else guess / bracket.low)[1])
    multiplier = 2.0 if exponent < 64 else math.ldexp(1.0, exponent // 32)
    grow = 8.0 if exponent > 1024 else 2.0
    away = (abs(bracket.low) < abs(bracket.high)) == up
    value = f0
    while True:
        bracket.count -= 1
        if bracket.count == 0 or (value < 0.0) != (f0 < 0.0):
            break
        if up:
            bracket.low = guess
        else:
            bracket.high = guess
        guess = guess * multiplier if away else guess / multiplier
        if guess > bracket.high if up else guess < bracket.low:
            guess = bracket.high if up else bracket.low
            value = -value
            break
        multiplier *= grow
        value = f(guess)[0]
    if bracket.count:
        if up:
            bracket.high = guess
        else:
            bracket.low = guess
        if multiplier > 16.0:
            return (start - guess) + _towards(f, guess, value, bracket, up=not up)
    return start - (bracket.high + bracket.low) / 2.0


__all__ = ["generic_quantile", "halley_iterate"]
