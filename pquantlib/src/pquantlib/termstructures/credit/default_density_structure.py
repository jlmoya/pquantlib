"""DefaultDensityStructure — default-density adapter.

# C++ parity: ql/termstructures/credit/defaultdensitystructure.{hpp,cpp}
   (v1.43).

Subclasses only need to override ``_default_density_impl(t)``;
``_survival_probability_impl(t)`` defaults to ``1 - integral_0^t p(tau) dtau``
(clamped at 0) with 48 points of the Gauss-Chebyshev quadrature, as in C++.
"""

from __future__ import annotations

from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.credit.hazard_rate_structure import integrate_from_zero


class DefaultDensityStructure(DefaultProbabilityTermStructure):
    """Adapter: subclasses implement p(t); S(t) = 1 - integral.

    Subclasses with closed-form integrals
    (InterpolatedDefaultDensityCurve uses interpolation primitives) should
    override ``_survival_probability_impl`` directly.
    """

    def _survival_probability_impl(self, t: float) -> float:
        """1 - integral_0^t p(tau) d tau (clamped at 0).

        # C++ parity: defaultdensitystructure.cpp:71-77.
        """
        return max(1.0 - integrate_from_zero(self._default_density_impl, t), 0.0)


__all__ = ["DefaultDensityStructure"]
