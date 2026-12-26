"""KahaleSmileSection — arbitrage-free inter- and extrapolation of a smile section.

# C++ parity: ql/termstructures/volatility/kahalesmilesection.{hpp,cpp} (v1.43).

Kahale, "An arbitrage-free interpolation of volatilities" (Risk, May 2004).
``SmileSectionUtils`` finds the arbitrage-free core of the source on a grid of
moneyness. Outside of it the call prices are extrapolated; inside they are those
of the source, or interpolated between the grid points.

C++ throws and catches while it looks for the first interval it can
extrapolate. Its ``catch (...)`` is ``_FAILURES`` here: the solver and the
checks raise a ``LibraryException``, as the quantile outside of (0, 1), and an
overflow an ``ArithmeticError``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.math import ieee
from pquantlib.math.constants import M_SQRT2, QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.boost_erf import erfc, erfc_inv
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.smile_section_utils import SmileSectionUtils
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.time.date import Date

_S_MAX = 5.0
_ACCURACY = 1.0e-12
_FAILURES = (LibraryException, ValueError, ArithmeticError)


def _cdf(x: float) -> float:
    """``boost::math::cdf`` of the standard normal distribution."""
    if math.isinf(x):
        return 0.0 if x < 0.0 else 1.0
    return erfc(-(x / M_SQRT2)) / 2.0


def _quantile(p: float) -> float:
    """``boost::math::quantile`` of the standard normal distribution."""
    return -erfc_inv(2.0 * p) * M_SQRT2


class _CFunction:
    """Call price of an interval: a Black price plus a line, or an exponential.

    # C++ parity: ``KahaleSmileSection::cFunction`` (kahalesmilesection.hpp:49-70).
    """

    __slots__ = ("a", "b", "exponential", "f", "s")

    def __init__(self, f: float, s: float, a: float, b: float, *, exponential: bool = False) -> None:
        self.f = f
        self.s = s
        self.a = a
        self.b = b
        self.exponential = exponential

    def __call__(self, k: float) -> float:
        if self.exponential:
            return ieee.exp(-self.a * k + self.b)
        if self.s < QL_EPSILON:
            return max(self.f - k, 0.0) + self.a * k + self.b
        # log(f / 0) is infinite
        d1 = ieee.log(self.f / k) / self.s + self.s / 2.0 if k > 0.0 else math.inf
        d2 = d1 - self.s
        return self.f * _cdf(d1) - k * _cdf(d2) + self.a * k + self.b


class _AHelper:
    """Difference to the right price of an interval, by the slope of the line.

    # C++ parity: ``KahaleSmileSection::aHelper`` (kahalesmilesection.hpp:72-94).
    """

    def __init__(self, k0: float, k1: float, c0: float, c1: float, c0p: float, c1p: float) -> None:
        self._k0, self._k1, self._c0, self._c1, self._c0p, self._c1p = k0, k1, c0, c1, c0p, c1p
        self.s = self.f = self.b = 0.0

    def __call__(self, a: float) -> float:
        d20 = _quantile(-self._c0p + a)
        d21 = _quantile(-self._c1p + a)
        alpha = (d20 - d21) / (ieee.log(self._k0) - ieee.log(self._k1))
        beta = d20 - alpha * ieee.log(self._k0)
        self.s = -1.0 / alpha
        self.f = ieee.exp(self.s * (beta + self.s / 2.0))
        qassert.require(self.f < QL_MAX_REAL, "dummy")
        self.b = self._c0 - _CFunction(self.f, self.s, a, 0.0)(self._k0)
        return _CFunction(self.f, self.s, a, self.b)(self._k1) - self._c1


class _SHelper:
    """Difference to the price at a strike, by the standard deviation, with the given slope there.

    # C++ parity: ``sHelper``, and ``sHelper1`` when the price at strike 0 is given
    # (kahalesmilesection.hpp:96-126).
    """

    def __init__(self, k: float, c: float, cp: float, c_at_zero: float | None = None) -> None:
        self._k, self._c, self._cp, self._c_at_zero = k, c, cp, c_at_zero
        self.f = self.b = 0.0

    def __call__(self, s: float) -> float:
        s = max(s, 0.0)
        d2 = _quantile(-self._cp)
        self.f = self._k * ieee.exp(s * d2 + s * s / 2.0)
        qassert.require(self.f < QL_MAX_REAL, "dummy")
        if self._c_at_zero is not None:
            self.b = self._c_at_zero - self.f
        return _CFunction(self.f, s, 0.0, self.b)(self._k) - self._c


class KahaleSmileSection(SmileSection):
    """Arbitrage-free smile section after Kahale.

    # C++ parity: ``class KahaleSmileSection`` (kahalesmilesection.hpp:44-179).
    """

    def __init__(
        self,
        *,
        base: SmileSection,
        atm: float | None = None,
        interpolate: bool = False,
        exponential_extrapolation: bool = False,
        delete_arbitrage_points: bool = False,
        moneyness_grid: Sequence[float] | None = None,
        gap: float = 1.0e-5,
        forced_left_index: int = -1,
        forced_right_index: int = 2**31 - 1,
    ) -> None:
        qassert.require(
            base.volatility_type() == VolatilityType.ShiftedLognormal,
            "KahaleSmileSection only supports shifted lognormal source sections",
        )
        # The dates and the time are those of the source, see below.
        super().__init__(
            exercise_time=base.exercise_time(),
            volatility_type=base.volatility_type(),
            shift=base.shift(),
        )
        self._source: SmileSection = base
        self._gap: float = gap
        self._interpolate: bool = interpolate
        self._exponential_extrapolation: bool = exponential_extrapolation
        self._forced_left_index: int = forced_left_index
        self._forced_right_index: int = forced_right_index

        utils = SmileSectionUtils(base, moneyness_grid, atm, delete_arbitrage_points)
        self._left_index, self._right_index = utils.arbitragefree_indices()
        # A shifted section is handled as a lognormal one with shifted strikes.
        self._k: list[float] = [k + base.shift() for k in utils.strike_grid()]
        self._c: list[float] = list(utils.call_prices())
        self._f: float = utils.atm_level() + base.shift()
        self._c_functions: list[_CFunction | None] = [None] * (self._right_index - self._left_index + 2)
        self._compute()

    # --- C++ ``KahaleSmileSection::compute`` (kahalesmilesection.cpp:64-226) ---

    def _compute(self) -> None:
        secl = self._extrapolate_left()
        if self._interpolate:
            self._interpolate_core(secl)
        self._extrapolate_right()

    @staticmethod
    def _solve(f: Callable[[float], float], guess: float, x_min: float, x_max: float) -> float:
        return Brent().solve(f, _ACCURACY, guess, x_min, x_max)

    def _secant(self, i: int) -> float:
        return (self._c[i + 1] - self._c[i]) / (self._k[i + 1] - self._k[i])

    def _extrapolate_left(self) -> float:
        """Fit the leftmost interval; return the secant from strike 0 to the core."""
        secl = 0.0
        while True:
            try:
                left = self._left_index
                k1, c1, c0 = self._k[left], self._c[left], self._c[0]
                secl = (c1 - c0) / (k1 - self._k[0])
                sec = self._secant(left)
                shift = self._source.shift()
                if self._interpolate:
                    c1p = (secl + sec) / 2.0
                else:
                    c1p = -self._source.digital_option_price(
                        k1 - shift + self._gap / 2.0, OptionType.Call, 1.0, self._gap
                    )
                    qassert.require(secl < c1p <= 0.0, "dummy")
                helper = _SHelper(k1, c1, c1p, c_at_zero=c0)
                s = self._solve(helper, 0.20, 0.00, _S_MAX)
                helper(s)
                self._c_functions[0] = _CFunction(helper.f, s, 0.0, helper.b)
                # Rounding can give digitals that are not monotonic or above 1.
                digital = self.digital_option_price((k1 - shift) / 2.0, OptionType.Call, 1.0, self._gap)
                qassert.require(-c1p <= digital <= 1.0, "dummy")
                if left >= self._forced_left_index:
                    break
            except _FAILURES:
                pass
            self._left_index += 1
            if self._left_index >= self._right_index:
                break
        qassert.require(
            self._left_index < self._right_index,
            f"can not extrapolate to left, right index of af region reached ({self._right_index})",
        )
        return secl

    def _interpolate_core(self, secl: float) -> None:
        cp0 = 0.0
        i = self._left_index
        while i < self._right_index:
            sec = self._secant(i)
            if i == self._left_index:
                cp0 = (secl + sec) / 2.0 if self._left_index > 0 else sec
            secr = 0.0 if i == self._right_index - 1 else self._secant(i + 1)
            cp1 = (sec + secr) / 2.0
            helper = _AHelper(self._k[i], self._k[i + 1], self._c[i], self._c[i + 1], cp0, cp1)
            try:
                a = self._solve(
                    helper, 0.5 * (cp1 + (1.0 + cp0)), cp1 + QL_EPSILON, 1.0 + cp0 - QL_EPSILON
                )
            except _FAILURES:
                # Drop the right point of the interval. The functions behind it are not set yet, so any of them can go.
                del self._k[i + 1]
                del self._c[i + 1]
                self._c_functions.pop()
                self._right_index -= 1
                continue
            helper(a)
            self._c_functions[i - self._left_index + 1 if self._left_index > 0 else 0] = _CFunction(
                helper.f, helper.s, a, helper.b
            )
            cp0 = cp1
            i += 1

    def _extrapolate_right(self) -> None:
        while True:
            success = True
            try:
                right = self._right_index
                k0, c0 = self._k[right], self._c[right]
                if self._interpolate:
                    cp0 = 0.5 * self._secant(right - 1)
                else:
                    cp0 = -self._source.digital_option_price(
                        k0 - self.shift() - self._gap / 2.0, OptionType.Call, 1.0, self._gap
                    )
                if self._exponential_extrapolation:
                    qassert.require(-cp0 / c0 > 0.0, "dummy")
                    function = _CFunction(0.0, 0.0, -cp0 / c0, ieee.log(c0) - cp0 / c0 * k0, exponential=True)
                else:
                    helper = _SHelper(k0, c0, cp0)
                    s = self._solve(helper, 0.20, 0.0, _S_MAX)
                    helper(s)
                    function = _CFunction(helper.f, s, 0.0, 0.0)
                self._c_functions[right - self._left_index + 1] = function
            except _FAILURES:
                self._right_index -= 1
                success = False
            if self._right_index > self._forced_right_index:
                self._right_index -= 1
                success = False
            if success or self._right_index <= self._left_index:
                break
        qassert.require(
            self._left_index < self._right_index,
            f"can not extrapolate to right, left index of af region reached ({self._left_index})",
        )

    # --- SmileSection interface ---

    def min_strike(self) -> float:
        return -self.shift()

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def atm_level(self) -> float:
        """The forward plus the shift, as in C++."""
        return self._f

    def exercise_date(self) -> Date:
        return self._source.exercise_date()

    def exercise_time(self) -> float:
        return self._source.exercise_time()

    def day_counter(self) -> DayCounter:
        return self._source.day_counter()

    def reference_date(self) -> Date:
        return self._source.reference_date()

    def left_core_strike(self) -> float:
        return self._k[self._left_index]

    def right_core_strike(self) -> float:
        return self._k[self._right_index]

    def core_indices(self) -> tuple[int, int]:
        """Indices of the first and the last strike of the core."""
        return self._left_index, self._right_index

    def _index(self, strike: float) -> int:
        i = bisect.bisect_right(self._k, strike) - self._left_index
        return max(min(i, self._right_index - self._left_index + 1), 0)

    def _function(self, shifted_strike: float) -> _CFunction | None:
        """The function of the strike, or ``None`` where the source counts."""
        i = self._index(shifted_strike)
        if self._interpolate or i in (0, self._right_index - self._left_index + 1):
            return self._c_functions[i]
        return None

    def option_price(self, strike: float, option_type: int = 1, discount: float = 1.0) -> float:
        # C++ parity: kahalesmilesection.cpp:228-244.
        shifted_strike = max(strike + self.shift(), QL_EPSILON)
        function = self._function(shifted_strike)
        if function is None:
            return self._source.option_price(strike, option_type, discount)
        c = function(shifted_strike)
        return discount * (c if option_type == OptionType.Call else c + shifted_strike - self._f)

    def _volatility_impl(self, strike: float) -> float:
        # C++ parity: kahalesmilesection.cpp:246-267, a put with the unshifted strike included.
        shifted_strike = max(strike + self.shift(), QL_EPSILON)
        function = self._function(shifted_strike)
        if function is None:
            return self._source.volatility(strike)
        c = function(shifted_strike)
        try:
            if shifted_strike >= self._f:
                std_dev = black_formula_implied_std_dev(OptionType.Call, shifted_strike, self._f, c)
            else:
                std_dev = black_formula_implied_std_dev(
                    OptionType.Put, shifted_strike, self._f, strike - self._f + c
                )
            return std_dev / ieee.sqrt(self.exercise_time())
        except _FAILURES:
            return 0.0


__all__ = ["KahaleSmileSection"]
