"""Gaussian orthogonal polynomial defined by the moments of a distribution.

# C++ parity: ql/math/integrals/momentbasedgaussianpolynomial.hpp (v1.44.1).

Subclasses supply :meth:`MomentBasedGaussianPolynomial.moment` (the ``i``-th
raw moment) and the weight ``w(x)``; the base derives the three-term
recurrence coefficients ``alpha`` / ``beta`` lazily through the modified-moment
determinant recursion ``z(k, i)``.

The recursion loses digits quickly for large ``n``. C++ therefore has the number
type as a template argument ``mp_real``, for which Boost's multiprecision types
can be given. Here it is the type that ``moment`` returns: ``float``, or
``Fraction`` or ``Decimal`` for coefficients without this loss.

References:

* G.H. Golub and J.H. Welsch, "Calculation of Gauss quadrature rules",
  Math. Comput. 23 (1969), 221-230.
* M. Morandi Cecchi and M. Redivo Zaglia, "Computing the coefficients of a
  recurrence formula for numerical integration by moments and modified
  moments", J. Comput. Appl. Math. 49 (1993).
"""

from __future__ import annotations

from abc import abstractmethod
from decimal import Decimal
from fractions import Fraction
from typing import cast

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.closeness import close_enough
from pquantlib.math.integrals.gaussian_orthogonal_polynomial import (
    OrthogonalPolynomialBase,
)


def _divide[N: (float, Fraction, Decimal)](a: N, b: N) -> N:
    if isinstance(a, float):
        return cast("N", ieee.divide(float(a), float(b)))
    return a / b


class MomentBasedGaussianPolynomial[N: (float, Fraction, Decimal) = float](OrthogonalPolynomialBase):
    """Orthogonal polynomial reconstructed from raw moments.

    # C++ parity: momentbasedgaussianpolynomial.hpp:48-68.
    """

    __slots__ = ("_b", "_c", "_z_tab")

    def __init__(self) -> None:
        self._z_tab: dict[tuple[int, int], N] = {}
        self._b: dict[int, N] = {}
        self._c: dict[int, N] = {}

    @abstractmethod
    def moment(self, i: int) -> N:
        """The ``i``-th raw moment of the distribution."""

    def mu_0(self) -> float:
        # C++ parity: momentbasedgaussianpolynomial.hpp:157-169. Only the
        # specialization for Real wants the zeroth moment to be one.
        m0 = self.moment(0)
        if not isinstance(m0, Fraction | Decimal):
            qassert.require(close_enough(m0, 1.0), "zero moment must by one.")
        return float(m0)

    def alpha(self, u: int) -> float:
        # C++ parity: momentbasedgaussianpolynomial.hpp:137-145.
        return float(self._alpha(u))

    def beta(self, u: int) -> float:
        # C++ parity: momentbasedgaussianpolynomial.hpp:147-156.
        return 1.0 if u == 0 else float(self._beta(u))

    # ---- internal modified-moment recursion ---------------------------

    def _z(self, k: int, i: int) -> N:
        # C++ parity: momentbasedgaussianpolynomial.hpp:73-100 (``z``).
        found = self._z_tab.get((k, i))
        if found is not None:
            return found
        if k == 0:
            result = self.moment(i)
        else:
            result = self._z(k - 1, i + 1) - self._alpha(k - 1) * self._z(k - 1, i)
            # z(-1, i) is zero
            if k > 1:
                result = result - self._beta(k - 1) * self._z(k - 2, i)
        self._z_tab[k, i] = result
        return result

    def _alpha(self, u: int) -> N:
        # C++ parity: momentbasedgaussianpolynomial.hpp:102-119 (``alpha_``).
        found = self._b.get(u)
        if found is not None:
            return found
        if u == 0:
            result = self.moment(1)
        else:
            result = _divide(-self._z(u - 1, u), self._z(u - 1, u - 1)) + _divide(self._z(u, u + 1), self._z(u, u))
        self._b[u] = result
        return result

    def _beta(self, u: int) -> N:
        # C++ parity: momentbasedgaussianpolynomial.hpp:121-135 (``beta_``), for u > 0.
        found = self._c.get(u)
        if found is None:
            found = _divide(self._z(u, u), self._z(u - 1, u - 1))
            self._c[u] = found
        return found


__all__ = ["MomentBasedGaussianPolynomial"]
