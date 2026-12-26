"""SmileSectionRNDCalculator — risk-neutral density implied by a smile.

# C++ parity: ql/methods/finitedifferences/utilities/smilesectionrndcalculator.{hpp,cpp} (v1.44.1).

Reads the risk-neutral terminal distribution of the underlying off a
:class:`~pquantlib.termstructures.volatility.smile_section.SmileSection`
via the Breeden-Litzenberger identity: the undiscounted digital call
price at strike ``K`` *is* ``P(S > K)``, and the density is its
derivative.

Every abscissa is in log-space: ``pdf`` and ``cdf`` take ``x = ln(S)``,
and ``invcdf`` returns ``ln(K)``.

Behaviours that the signatures do not show:

* ``pdf`` and ``cdf`` evaluate the smile directly and **never build the
  quantile grid**, so ``n_strikes`` and ``n_std`` affect ``invcdf`` only.
* The lower tail comes from digital puts and the upper one from digital calls,
  so that a small probability is never the difference of two numbers near one.
* The grid tabulates log-moneyness against the normal quantile
  ``z = Phi^-1(P(S <= K))``, which is a straight line for a lognormal smile. Its
  ends are searched, since fat wings reach a quantile much further out than a
  lognormal does. They are ``n_std``, or the last quantile the smile still
  prices, and ``invcdf`` saturates there.
* ``invcdf`` validates in the order exercise time → build grid → ``p``
  range. On a smile with no ATM level, ``invcdf(-1.0)`` therefore
  reports the missing ATM level, not the invalid probability.

Like :class:`~pquantlib.methods.finitedifferences.utilities.gbsm_rnd_calculator.GBSMRNDCalculator`,
this has no ``RiskNeutralDensityCalculator`` base class: that C++
interface is a single header of three pure virtuals, and this port
implements the three methods directly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.interpolations.cubic_interpolation import MonotonicCubicNaturalSpline
from pquantlib.payoffs import OptionType
from pquantlib.termstructures.volatility.smile_section import SmileSection

_INVERSE_NORMAL = InverseCumulativeNormal()


def _tail_probability(smile: SmileSection, strike: float, option_type: OptionType) -> float:
    """``P(S > K)`` for a call, ``P(S <= K)`` for a put. The gap grows with the strike, since the grid spans decades."""
    gap = max(abs(strike), QL_EPSILON) * 2.0e-6
    return min(max(smile.digital_option_price(strike, int(option_type), 1.0, gap), 0.0), 1.0)


def _normal_quantile_at(smile: SmileSection, forward: float, x: float) -> float | None:
    """``Phi^-1(P(S <= K))`` at log-moneyness ``x``, or None where the smile gives no usable probability."""
    strike = forward * ieee.exp(x)
    if not math.isfinite(strike) or strike <= 0.0:
        return None
    lower = x <= 0.0
    p = _tail_probability(smile, strike, OptionType.Put if lower else OptionType.Call)
    if p <= 0.0 or p >= 1.0:
        return None
    z = _INVERSE_NORMAL(p) if lower else -_INVERSE_NORMAL(p)
    return z if math.isfinite(z) else None


def _linspace(lo: float, hi: float, n: int) -> list[float]:
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


class SmileSectionRNDCalculator:
    """Risk-neutral terminal density / CDF / quantile implied by a smile.

    # C++ parity: ``class SmileSectionRNDCalculator``.

    Args:
        smile: the section the distribution is read off. It must supply an
            ATM level — wrap it in
            :class:`~pquantlib.termstructures.volatility.atm_smile_section.AtmSmileSection`
            if it does not. Only ``invcdf`` needs one.
        n_strikes: number of grid points laid out for the quantile
            function; at least 4.
        n_std: half-width of the grid, in normal quantiles; must be positive.
    """

    __slots__ = (
        "_forward",
        "_initialized",
        "_n_std",
        "_n_strikes",
        "_quantile_fn",
        "_smile",
        "_z_max",
        "_z_min",
    )

    def __init__(
        self,
        smile: SmileSection,
        n_strikes: int = 200,
        n_std: float = 8.0,
    ) -> None:
        # The C++ constructor also rejects a null SmileSection. A typed
        # ``SmileSection`` parameter statically excludes None, so that check is
        # skipped here — pyright would flag it as ``reportUnnecessaryComparison``,
        # and the repo drops such guards elsewhere for the same reason.
        qassert.require(n_strikes >= 4, f"at least 4 strikes required, got {n_strikes}")
        qassert.require(n_std > 0.0, f"nStd must be positive, got {n_std:g}")
        self._smile: SmileSection = smile
        self._n_strikes: int = n_strikes
        self._n_std: float = n_std
        self._initialized: bool = False
        self._forward: float = 0.0
        self._z_min: float = 0.0
        self._z_max: float = 0.0
        self._quantile_fn: MonotonicCubicNaturalSpline | None = None

    # --- internals ---------------------------------------------------------

    def _check_time(self, t: float) -> None:
        # C++ parity: ``SmileSectionRNDCalculator::checkTime``. ``close_enough``,
        # not ``==`` — but still not a way to reprice at another maturity.
        t_ref = self._smile.exercise_time()
        qassert.require(
            close_enough(t, t_ref),
            f"SmileSectionRNDCalculator: requested t={t:g} does not match "
            f"smile exercise time {t_ref:g}",
        )

    def _edge(self, target: float, z_atm: float, first_step: float) -> float:
        """Log-moneyness of the quantile ``target``, or of the last one on its side that the smile still prices.

        # C++ parity: the lambda ``edge`` in ``initialize()``.
        """
        tiny = 1.0e-12
        x, step = 0.0, first_step
        direction = 1.0 if target > z_atm else -1.0
        for _ in range(200):
            trial = x + direction * step
            z = _normal_quantile_at(self._smile, self._forward, trial)
            if z is None:
                # past where the smile still prices
                step *= 0.5
                if step < tiny:
                    break
                continue
            reached = z >= target if direction > 0.0 else z <= target
            if reached:
                lo, hi = min(x, trial), max(x, trial)
                while hi - lo > tiny:
                    mid = 0.5 * (lo + hi)
                    if mid <= lo or mid >= hi:
                        break
                    z_mid = _normal_quantile_at(self._smile, self._forward, mid)
                    if z_mid is None:
                        qassert.fail("SmileSectionRNDCalculator: could not refine a tail quantile")
                    if z_mid < target:
                        lo = mid
                    else:
                        hi = mid
                return 0.5 * (lo + hi)
            x = trial
            step *= 2.0
        return x

    def _sample(self, xs: Iterable[float]) -> tuple[list[float], list[float]]:
        """Quantiles and log-moneynesses at ``xs``, without the ones that do not increase the quantile."""
        zs: list[float] = []
        kept: list[float] = []
        last = -QL_MAX_REAL
        for x in xs:
            z = _normal_quantile_at(self._smile, self._forward, x)
            if z is not None and z > last + 1.0e-12:
                zs.append(z)
                kept.append(x)
                last = z
        return zs, kept

    def _initialize(self) -> None:
        """Build the grid and the monotone spline from normal quantiles to log-moneyness.

        # C++ parity: ``SmileSectionRNDCalculator::initialize``. Lazy and
        # idempotent — the grid is a pure function of the smile and the two
        # constructor arguments.
        """
        if self._initialized:
            return

        self._forward = forward = self._smile.atm_level()
        qassert.require(
            not math.isnan(forward),
            "SmileSectionRNDCalculator: smile->atmLevel() returned Null<Real>(); "
            "wrap with AtmSmileSection to supply one",
        )

        t = self._smile.exercise_time()
        log_std = self._smile.volatility(forward) * ieee.sqrt(t)
        qassert.require(
            log_std > 0.0, f"SmileSectionRNDCalculator: non-positive at-the-money volatility {log_std:g}"
        )
        z_atm = _normal_quantile_at(self._smile, forward, 0.0)
        if z_atm is None:
            qassert.fail("SmileSectionRNDCalculator: could not determine the quantile at the forward")

        x_max = self._edge(self._n_std, z_atm, 0.5 * log_std)
        x_min = self._edge(-self._n_std, z_atm, 0.5 * log_std)
        qassert.require(
            x_max > x_min,
            "SmileSectionRNDCalculator: could not bracket the quantile range; "
            "the smile returns no usable tail probability",
        )

        # The first pass finds the shape of the map, the second one places the nodes at equal distances of the
        # quantile, which is where the users of the inverse look.
        z, x = self._sample(_linspace(x_min, x_max, min(100, self._n_strikes)))
        qassert.require(
            len(z) >= 4,
            f"SmileSectionRNDCalculator: too few usable quantile points ({len(z)}) in the locating pass",
        )
        coarse = MonotonicCubicNaturalSpline(np.asarray(z), np.asarray(x))
        z, x = self._sample(coarse(target) for target in _linspace(z[0], z[-1], self._n_strikes))
        qassert.require(
            len(z) >= 4,
            f"SmileSectionRNDCalculator: too few usable quantile points ({len(z)}) after deduplication",
        )
        self._quantile_fn = MonotonicCubicNaturalSpline(np.asarray(z), np.asarray(x))
        self._z_min, self._z_max = z[0], z[-1]
        self._initialized = True

    # --- the three RiskNeutralDensityCalculator methods --------------------

    def pdf(self, x: float, t: float | None = None) -> float:
        """Density of ``ln(S)`` at ``x``.

        # C++ parity: ``pdf(Real, Time)`` and the one-argument overload, which
        # simply passes the smile's own exercise time. Deliberately does *not*
        # touch the quantile grid.
        """
        t = self._smile.exercise_time() if t is None else t
        self._check_time(t)
        s = ieee.exp(x)
        return s * self._smile.density(s, 1.0)

    def cdf(self, x: float, t: float | None = None) -> float:
        """Cumulative probability that ``ln(S)`` is at or below ``x``.

        # C++ parity: ``cdf(Real, Time)`` plus the one-argument overload.
        """
        t = self._smile.exercise_time() if t is None else t
        self._check_time(t)
        k = ieee.exp(x)
        # NaN, the missing level, is not above any strike
        if k <= self._smile.atm_level():
            return _tail_probability(self._smile, k, OptionType.Put)
        return 1.0 - _tail_probability(self._smile, k, OptionType.Call)

    def invcdf(self, p: float, t: float | None = None) -> float:
        """Quantile of ``ln(S)`` at probability ``p``.

        # C++ parity: ``invcdf(Real, Time)`` plus the one-argument overload.
        # The order of the checks is load-bearing and mirrors C++: exercise
        # time first, then the grid is built — which is where a missing ATM
        # level is reported — and only then is ``p`` range-checked.
        """
        t = self._smile.exercise_time() if t is None else t
        self._check_time(t)
        self._initialize()
        qassert.require(0.0 < p < 1.0, f"p must be in (0, 1), got {p:g}")
        assert self._quantile_fn is not None
        z = min(max(_INVERSE_NORMAL(p), self._z_min), self._z_max)
        return ieee.log(self._forward) + self._quantile_fn(z)


__all__ = ["SmileSectionRNDCalculator"]
