"""HazardRateStructure — hazard-rate adapter.

# C++ parity: ql/termstructures/credit/hazardratestructure.{hpp,cpp}
   (v1.43).

Subclasses only need to override ``_hazard_rate_impl(t)``;
``_survival_probability_impl(t)`` defaults to ``exp(-integral_0^t h(tau) dtau)``
with 48 points of the Gauss-Chebyshev quadrature, as in C++. Its error
(about 2e-4 of the integral) is part of every price, so a more exact
quadrature would give other results than C++.

``_default_density_impl(t)`` is h(t) * S(t) (closed form).
"""

from __future__ import annotations

from functools import cache

from pquantlib import qassert
from pquantlib.math.ieee import exp
from pquantlib.math.integrals.gaussian_quadrature import GaussChebyshevIntegration
from pquantlib.math.integrals.integrator import RealFunction
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)


@cache
def _integration() -> GaussChebyshevIntegration:
    # Building the nodes takes an eigenvalue decomposition, so all curves share one.
    return GaussChebyshevIntegration(48)


def integrate_from_zero(f: RealFunction, t: float) -> float:
    """The integral of ``f`` over [0, t] with the quadrature of the credit curves.

    # C++ parity: the nodes are mapped from [-1, 1] to [0, t] as by ``remapper`` in
    # hazardratestructure.cpp and ``t_remapper`` in defaultdensitystructure.cpp.
    """
    return _integration()(lambda x: f((x + 1.0) * t / 2.0)) * t / 2.0


class HazardRateStructure(DefaultProbabilityTermStructure):
    """Adapter: subclasses implement h(t); S(t) is computed by quadrature.

    Warning: numerical integration may be imprecise. Subclasses with
    closed-form S(t) (FlatHazardRate, InterpolatedHazardRateCurve) should
    override ``_survival_probability_impl`` for efficiency + exactness.
    """

    def _hazard_rate_impl(self, t: float) -> float:
        qassert.fail(
            "hazardRateImpl() must be implemented by a class derived from HazardRateStructure",
        )
        # qassert.fail raises; this line is unreachable but keeps
        # static analyzers happy.
        return 0.0

    def _survival_probability_impl(self, t: float) -> float:
        """exp(-integral_0^t h(tau) d tau).

        # C++ parity: hazardratestructure.cpp:77-82.
        """
        return exp(-integrate_from_zero(self._hazard_rate_impl, t))

    def _default_density_impl(self, t: float) -> float:
        """p(t) = h(t) * S(t).

        # C++ parity: inline in hazardratestructure.hpp:106-108.
        """
        return self._hazard_rate_impl(t) * self._survival_probability_impl(t)


__all__ = ["HazardRateStructure", "integrate_from_zero"]
