"""Rebonato's abcd functional form for the instantaneous volatility.

# C++ parity: ql/termstructures/volatility/abcd.{hpp,cpp} (v1.43).

.. math::

   f(T - t) = [a + b (T - t)] e^{-c (T - t)} + d

C++ overloads have names of their own here: ``instantaneous_covariance`` is
the ``covariance`` with three arguments, and ``covariance_primitive`` is the
``primitive`` with three.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.math.abcd_math_function import AbcdMathFunction
from pquantlib.math.closeness import close
from pquantlib.pricingengines._ieee_arithmetic import div, exp, sqrt


class AbcdFunction(AbcdMathFunction):
    """Instantaneous volatility with its covariance integrals.

    # C++ parity: ``class AbcdFunction``.
    """

    __slots__ = ()

    def __init__(self, a: float = -0.06, b: float = 0.17, c: float = 0.54, d: float = 0.17) -> None:
        super().__init__(a, b, c, d)

    def maximum_volatility(self) -> float:
        return self.maximum_value()

    def short_term_volatility(self) -> float:
        """The volatility at time 0."""
        return self(0.0)

    def long_term_volatility(self) -> float:
        """The volatility for time to infinity."""
        return self.long_term_value()

    # --- covariance / variance --------------------------------------------

    def instantaneous_covariance(self, u: float, t: float, s: float) -> float:
        """Instantaneous covariance ``f(T-u) f(S-u)`` at time ``u``.

        # C++ parity: AbcdFunction::covariance(Time t, Time T, Time S) /
        # instantaneousCovariance.
        """
        return self(t - u) * self(s - u)

    def covariance(self, t1: float, t2: float, t: float, s: float) -> float:
        """Integral of the instantaneous covariance over ``[t1, t2]``.

        # C++ parity: AbcdFunction::covariance(Time t1, Time t2, Time T, Time S).
        """
        qassert.require(
            t1 <= t2,
            f"integrations bounds ({t1},{t2}) are in reverse order",
        )
        cut_off = min(s, t)
        if t1 >= cut_off:
            return 0.0
        cut_off = min(t2, cut_off)
        return self.covariance_primitive(cut_off, t, s) - self.covariance_primitive(t1, t, s)

    def variance(self, t_min: float, t_max: float, t: float) -> float:
        """Variance over ``[t_min, t_max]`` of the ``T``-fixing rate.

        # C++ parity: AbcdFunction::variance.
        """
        return self.covariance(t_min, t_max, t, t)

    def volatility(self, t_min: float, t_max: float, t: float) -> float:
        """Average volatility over ``[t_min, t_max]`` of the ``T``-fixing rate.

        # C++ parity: AbcdFunction::volatility.
        """
        if t_max == t_min:
            return self.instantaneous_volatility(t_max, t)
        qassert.require(t_max > t_min, "tMax must be > tMin")
        return sqrt(self.variance(t_min, t_max, t) / (t_max - t_min))

    def instantaneous_volatility(self, u: float, t: float) -> float:
        """Instantaneous volatility ``f(T-u)`` at time ``u``.

        # C++ parity: AbcdFunction::instantaneousVolatility.
        """
        return sqrt(self.instantaneous_variance(u, t))

    def instantaneous_variance(self, u: float, t: float) -> float:
        """Instantaneous variance ``f(T-u)^2`` at time ``u``."""
        return self.instantaneous_covariance(u, t, t)

    # --- primitive (indefinite covariance integral) -----------------------

    def covariance_primitive(self, t: float, t_fix: float, s: float) -> float:
        """Indefinite integral ``int f(T-t) f(S-t) dt`` evaluated at ``t``.

        # C++ parity: AbcdFunction::primitive. ``t_fix`` is the C++ ``T``.
        """
        a = self._a
        b = self._b
        c = self._c
        d = self._d
        # C++ parity: uses the C++ arg names T (=t_fix) and S (=s).
        big_t = t_fix
        if big_t < t or s < t:
            return 0.0

        if close(c, 0.0):
            v = a + d
            return t * (
                v * v
                + v * b * s
                + v * b * big_t
                - v * b * t
                + b * b * s * big_t
                - 0.5 * b * b * t * (s + big_t)
                + b * b * t * t / 3.0
            )

        k1 = exp(c * t)
        k2 = exp(c * s)
        k3 = exp(c * big_t)

        return div(
            b * b * (
                -1
                - 2 * c * c * s * big_t
                - c * (s + big_t)
                + k1 * k1 * (1 + c * (s + big_t - 2 * t) + 2 * c * c * (s - t) * (big_t - t))
            )
            + 2 * c * c * (
                2 * d * a * (k2 + k3) * (k1 - 1)
                + a * a * (k1 * k1 - 1)
                + 2 * c * d * d * k2 * k3 * t
            )
            + 2 * b * c * (
                a * (-1 - c * (s + big_t) + k1 * k1 * (1 + c * (s + big_t - 2 * t)))
                - 2 * d * (
                    k3 * (1 + c * s)
                    + k2 * (1 + c * big_t)
                    - k1 * k3 * (1 + c * (s - t))
                    - k1 * k2 * (1 + c * (big_t - t))
                )
            ),
            4 * c * c * c * k2 * k3,
        )


class AbcdSquared:
    """Product of two abcd evaluations, as an integrand in ``t``.

    # C++ parity: ``class AbcdSquared`` (ql/termstructures/volatility/abcd.hpp:93,
    # ql/termstructures/volatility/abcd.cpp:99-105).

    C++ calls this "Helper class used by unit tests", and it is exactly

    .. code-block:: cpp

        Real AbcdSquared::operator()(Time t) const {
            return abcd_->covariance(t, T_, S_);      // abcd.cpp:104
        }

    i.e. ``f(T - t) * f(S - t)`` — the *instantaneous* covariance
    (``AbcdFunction::covariance(Time, Time, Time)``, abcd.cpp:43-45), which is
    the same expression as ``AbcdFunction::instantaneousCovariance``
    (abcd.cpp:68-70). The name is a mild misnomer: it is a square only when
    ``T == S``.

    Its purpose is to be handed to a numerical integrator so that the result
    can be compared against the closed-form
    :meth:`AbcdFunction.covariance_primitive` — which is why it is a callable object with
    a single ``Time`` argument rather than a free function.
    """

    def __init__(
        self,
        a: float,
        b: float,
        c: float,
        d: float,
        t_fix: float,
        s: float,
    ) -> None:
        """Bind the abcd parameters and the two fixing times.

        Args:
            a, b, c, d: Rebonato abcd parameters.
            t_fix: the C++ ``T`` — first rate's fixing time.
            s: the C++ ``S`` — second rate's fixing time.
        """
        # C++ parity: abcd.cpp:99-101 — builds an AbcdFunction and stores T, S.
        self._abcd: AbcdFunction = AbcdFunction(a, b, c, d)
        self._t_fix: float = t_fix
        self._s: float = s

    def __call__(self, t: float) -> float:
        """``f(T - t) * f(S - t)``.

        # C++ parity: abcd.cpp:103-105 — ``abcd_->covariance(t, T_, S_)``,
        # which dispatches to the three-argument overload at abcd.cpp:43-45.
        # PQuantLib splits that overload out under the name
        # ``instantaneous_covariance`` (see this module's header note).
        """
        return self._abcd.instantaneous_covariance(t, self._t_fix, self._s)


def abcd_black_volatility(u: float, a: float, b: float, c: float, d: float) -> float:
    """Average (Black) volatility over ``[0, u]`` of the rate that fixes at ``u``.

    # C++ parity: ``abcdBlackVolatility`` (abcd.hpp). This, and not the
    # instantaneous volatility, is what the abcd fits compare with the market.
    """
    return AbcdFunction(a, b, c, d).volatility(0.0, u, u)
