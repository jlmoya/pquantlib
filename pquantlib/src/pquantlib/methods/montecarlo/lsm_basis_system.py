"""LsmBasisSystem: polynomial basis for the Longstaff-Schwartz regression.

# C++ parity: ql/methods/montecarlo/lsmbasissystem.{hpp,cpp} (v1.43).

Besides the monomials there are the six families of
:mod:`~pquantlib.math.integrals.gaussian_orthogonal_polynomial`, each multiplied by the square root of its weight. Outside
of the interval where the weight is defined the values are infinite or NaN, as in C++.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math.integrals.gaussian_orthogonal_polynomial import (
    GaussChebyshev2ndPolynomial,
    GaussChebyshevPolynomial,
    GaussHermitePolynomial,
    GaussHyperbolicPolynomial,
    GaussLaguerrePolynomial,
    GaussLegendrePolynomial,
    OrthogonalPolynomialBase,
)


class PolynomialType(IntEnum):
    """Polynomial family for the LSM regression basis.

    # C++ parity: ``LsmBasisSystem::PolynomialType`` (lsmbasissystem.hpp:39-42).
    """

    Monomial = 0
    Laguerre = 1
    Hermite = 2
    Hyperbolic = 3
    Legendre = 4
    Chebyshev = 5
    Chebyshev2nd = 6


_POLYNOMIALS: Final[dict[PolynomialType, type[OrthogonalPolynomialBase]]] = {
    PolynomialType.Laguerre: GaussLaguerrePolynomial,
    PolynomialType.Hermite: GaussHermitePolynomial,
    PolynomialType.Hyperbolic: GaussHyperbolicPolynomial,
    PolynomialType.Legendre: GaussLegendrePolynomial,
    PolynomialType.Chebyshev: GaussChebyshevPolynomial,
    PolynomialType.Chebyshev2nd: GaussChebyshev2ndPolynomial,
}


def _make_monomial(order: int) -> Callable[[float], float]:
    """Return ``x -> x^order``."""

    def fn(x: float) -> float:
        # C++ parity: MonomialFct::operator() — manual power loop.
        result = 1.0
        for _ in range(order):
            result *= x
        return result

    return fn


def _make_weighted(polynomial: OrthogonalPolynomialBase, order: int) -> Callable[[float], float]:
    """Return ``x -> weightedValue(order, x)`` of ``polynomial``."""

    def fn(x: float) -> float:
        return polynomial.weighted_value(order, x)

    return fn


def _next_order_tuples(tuples: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Generate all unique order-(N+1) tuples from order-N tuples.

    # C++ parity: anonymous ``next_order_tuples`` in lsmbasissystem.cpp:83-103.

    Inputs are tuples of nonneg ints all summing to N; outputs sum to N+1.
    Implemented by lifting each tuple +1 on each axis and de-duplicating
    via a ``set``. The set returns tuples in arbitrary order, but the C++
    version stores in ``std::set<std::vector<Size>>`` which is
    lex-sorted; we sort to match that ordering deterministically.
    """
    qassert.require(len(tuples) > 0, "empty tuples")
    dim = len(tuples[0])
    seen: set[tuple[int, ...]] = set()
    for k in range(dim):
        for t in tuples:
            lifted = list(t)
            lifted[k] += 1
            seen.add(tuple(lifted))
    return sorted(seen)


class LsmBasisSystem:
    """Polynomial basis system for Longstaff-Schwartz regression.

    # C++ parity: ``class LsmBasisSystem`` (lsmbasissystem.hpp:37-49).

    Static-only — never instantiated. The two factory methods mirror
    the C++ ``pathBasisSystem`` and ``multiPathBasisSystem`` exactly:
    they return lists of basis-function callables.
    """

    @staticmethod
    def path_basis_system(
        order: int, polynomial_type: PolynomialType
    ) -> list[Callable[[float], float]]:
        """Return ``order+1`` basis callables ``Real -> Real``.

        # C++ parity: ``LsmBasisSystem::pathBasisSystem`` (lsmbasissystem.cpp:109-157).

        For ``Monomial`` they are ``x -> x^i``, for the other families
        ``sqrt(w(x)) * value(i, x)``.
        """
        qassert.require(order >= 0, "order must be nonneg")
        if polynomial_type == PolynomialType.Monomial:
            return [_make_monomial(i) for i in range(order + 1)]
        qassert.require(polynomial_type in _POLYNOMIALS, "unknown regression type")
        polynomial = _POLYNOMIALS[polynomial_type]()
        return [_make_weighted(polynomial, i) for i in range(order + 1)]

    @staticmethod
    def multi_path_basis_system(
        dim: int, order: int, polynomial_type: PolynomialType
    ) -> list[Callable[[npt.NDArray[np.float64]], float]]:
        """Return multi-dimensional basis callables ``ndarray -> Real``.

        # C++ parity: ``LsmBasisSystem::multiPathBasisSystem`` (lsmbasissystem.cpp:159-182).

        Each callable evaluates a product
        ``prod_k pathBasis[o_k](x_k)`` for some multi-order
        ``(o_1, ..., o_dim)`` with ``sum(o_k) <= order``. The C++
        version emits exactly one callable per such tuple, with the
        ordering ``(0,...,0)`` first then all tuples of order 1 lex-
        sorted, etc.
        """
        qassert.require(dim > 0, "zero dimension")
        single = LsmBasisSystem.path_basis_system(order, polynomial_type)

        def make_term(tuple_orders: tuple[int, ...]) -> Callable[[npt.NDArray[np.float64]], float]:
            # Capture the per-axis basis fns at fixed orders.
            fns = [single[o] for o in tuple_orders]

            def fn(a: npt.NDArray[np.float64]) -> float:
                # C++ parity: MultiDimFct::operator() — product of axis values.
                val = fns[0](float(a[0]))
                for k in range(1, len(fns)):
                    val *= fns[k](float(a[k]))
                return val

            return fn

        # Order 0 — the (0, 0, ..., 0) tuple
        zero_tuple = (0,) * dim
        result: list[Callable[[npt.NDArray[np.float64]], float]] = [
            make_term(zero_tuple)
        ]
        if order == 0:
            return result

        tuples: list[tuple[int, ...]] = [zero_tuple]
        for _ in range(1, order + 1):
            tuples = _next_order_tuples(tuples)
            for t in tuples:
                result.append(make_term(t))
        return result


__all__ = ["LsmBasisSystem", "PolynomialType"]
