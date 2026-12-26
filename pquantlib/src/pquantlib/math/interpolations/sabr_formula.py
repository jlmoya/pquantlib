"""SABR closed-form volatility — Hagan 2002 + Bachelier-vol variant.

# C++ parity: ql/termstructures/volatility/sabr.{hpp,cpp} (v1.43).

Implements:

* :func:`sabr_volatility` — shifted-lognormal Hagan 2002 closed form.
* :func:`sabr_normal_volatility` — Bachelier (normal) vol per Deloitte
  whitepaper (referenced in the C++ comment block).
* :func:`shifted_sabr_volatility` — `sabr_volatility(K+shift, F+shift, ...)`.
* :func:`sabr_floch_kennedy_volatility` — the expansion of Le Floc'h and Kennedy.
* :func:`sabr_guess` — parameters for the start of a calibration.
* :func:`validate_sabr_parameters` — input-bound checks shared by the
  fitter (``SabrInterpolation``) and the smile section (``SabrSmileSection``).

Hagan 2002 formula structure (lognormal arm):

.. code-block:: text

   z      = (nu / alpha) * sqrt(F * K)^(1-beta) * log(F/K)
   B      = 1 - 2 rho z + z^2
   x(z)   = log((sqrt(B) + z - rho) / (1 - rho))
   D      = sqrt(F * K)^(1-beta) * (1 + C/24 + C^2/1920)   where C = (1-beta)^2 log(F/K)^2
   sigma  = (alpha / D) * (z / x(z)) * d

with ``d`` the standard correction factor; near-ATM the ``z / x(z)``
factor is replaced by a Taylor expansion to avoid catastrophic
cancellation.

Bachelier (normal) variant is provided for swap-rate models that prefer
normal vols; both variants share the same ``z``, ``B``, ``x(z)`` path
plus different scale factors.

The free functions use ``# noqa: N803,N806`` per the Phase 9 C task
brief — math-symbol variable names (``alpha``, ``beta``, ``nu``, ``rho``,
``K``, ``F``, ``T``, ``sigma``) are intentional carryovers from the
Hagan paper / C++ source.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from pquantlib import qassert
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.cubic_roots import cubic_roots
from pquantlib.math.ieee import divide, log, power, sqrt
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.utilities.data_formatters import rate

# the (z / x(z)) form is precise enough once z^2 is a little more than epsilon
_TAYLOR_BRANCH_THRESHOLD: Final = QL_EPSILON * 10


# --- bounds ------------------------------------------------------------


def validate_sabr_parameters(
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> None:
    """Validate (alpha, beta, nu, rho) per the C++ ``validateSabrParameters``.

    # C++ parity: ``validateSabrParameters`` (sabr.cpp:149-161).

    - ``alpha > 0``
    - ``0 <= beta <= 1``
    - ``nu >= 0``
    - ``rho * rho < 1``
    """
    # a calibration gets here for every strike: the messages are only made if they are needed
    if not alpha > 0.0:
        qassert.fail(f"alpha must be positive: {alpha:g} not allowed")
    if not 0.0 <= beta <= 1.0:
        qassert.fail(f"beta must be in (0.0, 1.0): {beta:g} not allowed")
    if not nu >= 0.0:
        qassert.fail(f"nu must be non negative: {nu:g} not allowed")
    if not rho * rho < 1.0:
        qassert.fail(f"rho square must be less than one: {rho:g} not allowed")


# --- lognormal (shifted) -----------------------------------------------


def unsafe_sabr_lognormal_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> float:
    """Closed-form Hagan 2002 lognormal SABR volatility — no input checks, so the result can be NaN.

    # C++ parity: ``unsafeSabrLogNormalVolatility`` (sabr.cpp:37-76).
    """
    one_minus_beta = 1.0 - beta
    A = power(forward * strike, one_minus_beta)  # noqa: N806
    sqrt_a = sqrt(A)
    if not close(forward, strike):
        log_m = log(divide(forward, strike))
    else:
        epsilon = divide(forward - strike, strike)
        log_m = epsilon - 0.5 * epsilon * epsilon
    z = divide(nu, alpha) * sqrt_a * log_m
    B = 1.0 - 2.0 * rho * z + z * z  # noqa: N806
    C = one_minus_beta * one_minus_beta * log_m * log_m  # noqa: N806
    tmp = divide(sqrt(B) + z - rho, 1.0 - rho)
    xx = log(tmp)
    D = sqrt_a * (1.0 + C / 24.0 + C * C / 1920.0)  # noqa: N806
    d = 1.0 + expiry_time * (
        divide(one_minus_beta * one_minus_beta * alpha * alpha, 24.0 * A)
        + divide(0.25 * rho * beta * nu * alpha, sqrt_a)
        + (2.0 - 3.0 * rho * rho) * (nu * nu / 24.0)
    )
    if abs(z * z) > _TAYLOR_BRANCH_THRESHOLD:
        multiplier = divide(z, xx)
    else:
        multiplier = 1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
    return divide(alpha, D) * multiplier * d


def unsafe_sabr_normal_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> float:
    """Closed-form Bachelier SABR normal volatility — no input checks, so the result can be NaN.

    # C++ parity: ``unsafeSabrNormalVolatility`` (sabr.cpp:94-132).
    """
    one_minus_beta = 1.0 - beta
    minus_beta = -beta
    A = power(forward * strike, one_minus_beta)  # noqa: N806
    sqrt_a = sqrt(A)
    if not close(forward, strike):
        log_m = log(divide(forward, strike))
    else:
        epsilon = divide(forward - strike, strike)
        log_m = epsilon - 0.5 * epsilon * epsilon
    z = divide(nu, alpha) * sqrt_a * log_m
    B = 1.0 - 2.0 * rho * z + z * z  # noqa: N806
    C = one_minus_beta * one_minus_beta * log_m * log_m  # noqa: N806
    D = log_m * log_m  # noqa: N806
    tmp = divide(sqrt(B) + z - rho, 1.0 - rho)
    xx = log(tmp)
    E_1 = 1.0 + D / 24.0 + D * D / 1920.0  # noqa: N806
    E_2 = 1.0 + C / 24.0 + C * C / 1920.0  # noqa: N806
    E = divide(E_1, E_2)  # noqa: N806
    d = 1.0 + expiry_time * (
        divide(minus_beta * (2 - beta) * alpha * alpha, 24.0 * A)
        + divide(0.25 * rho * beta * nu * alpha, sqrt_a)
        + (2.0 - 3.0 * rho * rho) * (nu * nu / 24.0)
    )
    if abs(z * z) > _TAYLOR_BRANCH_THRESHOLD:
        multiplier = divide(z, xx)
    else:
        multiplier = 1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
    F_scale = alpha * power(forward * strike, beta / 2.0)  # noqa: N806
    return F_scale * E * multiplier * d


def _unsafe_sabr_smile(
    strikes: Sequence[float],
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    volatility_type: VolatilityType,
) -> list[float]:
    """:func:`unsafe_sabr_volatility` of every strike, with the same operations in the same order.

    A calibration spends most of its time here. So what does not depend on the strike is calculated once, and the
    arithmetic is Python's own: where that raises instead of giving an infinity or a NaN, the function for one
    strike has the answer.
    """
    normal = volatility_type == VolatilityType.Normal
    one_minus_beta = 1.0 - beta
    one_minus_beta_2 = one_minus_beta * one_minus_beta
    half_beta = beta / 2.0
    one_minus_rho = 1.0 - rho
    two_rho = 2.0 * rho
    half_rho = 0.5 * rho
    nu_over_alpha = divide(nu, alpha)
    d_1 = (-beta * (2 - beta) if normal else one_minus_beta_2) * alpha * alpha
    d_2 = 0.25 * rho * beta * nu * alpha
    d_3 = (2.0 - 3.0 * rho * rho) * (nu * nu / 24.0)
    m_2 = 3.0 * rho * rho - 2.0
    volatilities: list[float] = []
    for strike in strikes:
        try:
            product = forward * strike
            A = math.pow(product, one_minus_beta)  # noqa: N806
            sqrt_a = math.sqrt(A)
            if not close(forward, strike):
                log_m = math.log(forward / strike)
            else:
                epsilon = (forward - strike) / strike
                log_m = epsilon - 0.5 * epsilon * epsilon
            z = nu_over_alpha * sqrt_a * log_m
            C = one_minus_beta_2 * log_m * log_m  # noqa: N806
            d = 1.0 + expiry_time * (d_1 / (24.0 * A) + d_2 / sqrt_a + d_3)
            if z * z > _TAYLOR_BRANCH_THRESHOLD:
                xx = math.log((math.sqrt(1.0 - two_rho * z + z * z) + z - rho) / one_minus_rho)
                multiplier = z / xx
            else:
                multiplier = 1.0 - half_rho * z - m_2 * z * z / 12.0
            if normal:
                D = log_m * log_m  # noqa: N806
                E_1 = 1.0 + D / 24.0 + D * D / 1920.0  # noqa: N806
                E_2 = 1.0 + C / 24.0 + C * C / 1920.0  # noqa: N806
                volatility = alpha * math.pow(product, half_beta) * (E_1 / E_2) * multiplier * d
            else:
                volatility = alpha / (sqrt_a * (1.0 + C / 24.0 + C * C / 1920.0)) * multiplier * d
        except (ArithmeticError, ValueError):
            volatility = unsafe_sabr_volatility(
                strike, forward, expiry_time, alpha, beta, nu, rho, volatility_type
            )
        volatilities.append(volatility)
    return volatilities


def unsafe_sabr_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> float:
    """Internal dispatch between lognormal / normal arms — no checks.

    # C++ parity: ``unsafeSabrVolatility`` (sabr.cpp:134-147).
    """
    if volatility_type == VolatilityType.Normal:
        return unsafe_sabr_normal_volatility(
            strike, forward, expiry_time, alpha, beta, nu, rho
        )
    return unsafe_sabr_lognormal_volatility(
        strike, forward, expiry_time, alpha, beta, nu, rho
    )


def unsafe_shifted_sabr_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    shift: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> float:
    """Internal shifted dispatch — no checks.

    # C++ parity: ``unsafeShiftedSabrVolatility`` (sabr.cpp:78-92).

    Reduces to the unshifted formula with both strike and forward shifted
    by ``+shift``.
    """
    return unsafe_sabr_volatility(
        strike + shift,
        forward + shift,
        expiry_time,
        alpha,
        beta,
        nu,
        rho,
        volatility_type,
    )


# --- public API --------------------------------------------------------


def sabr_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> float:
    """SABR closed-form volatility (lognormal or normal arm).

    # C++ parity: ``sabrVolatility`` (sabr.cpp:163-180).

    Args:
        strike: option strike (must be > 0).
        forward: ATM forward rate (must be > 0).
        expiry_time: option expiry in year fractions (must be >= 0).
        alpha: SABR ``alpha`` (vol of vol scale, > 0).
        beta: SABR ``beta`` (CEV exponent, in [0, 1]).
        nu: SABR ``nu`` (vol of vol, >= 0).
        rho: SABR ``rho`` (correlation, |rho| < 1).
        volatility_type: ``ShiftedLognormal`` (default) selects the
            standard Hagan 2002 formula; ``Normal`` selects the
            Bachelier variant.

    Returns:
        SABR volatility (lognormal or absolute, depending on
        ``volatility_type``).
    """
    if not strike > 0.0:
        qassert.fail(f"strike must be positive: {rate(strike)} not allowed")
    if not forward > 0.0:
        qassert.fail(f"at the money forward rate must be positive: {rate(forward)} not allowed")
    if not expiry_time >= 0.0:
        qassert.fail(f"expiry time must be non-negative: {expiry_time:g} not allowed")
    validate_sabr_parameters(alpha, beta, nu, rho)
    return unsafe_sabr_volatility(
        strike, forward, expiry_time, alpha, beta, nu, rho, volatility_type
    )


def sabr_normal_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> float:
    """SABR Bachelier (normal) volatility — convenience wrapper.

    # C++ parity: equivalent to ``sabrVolatility(K, F, T, alpha, beta,
    # nu, rho, VolatilityType::Normal)``.

    Same bound-checks as :func:`sabr_volatility`.
    """
    return sabr_volatility(
        strike,
        forward,
        expiry_time,
        alpha,
        beta,
        nu,
        rho,
        VolatilityType.Normal,
    )


def shifted_sabr_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    shift: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> float:
    """Shifted SABR closed-form volatility.

    # C++ parity: ``shiftedSabrVolatility`` (sabr.cpp:182-200).

    With ``shift = 0`` this is identical to :func:`sabr_volatility`.
    """
    if not strike + shift > 0.0:
        qassert.fail(f"strike+shift must be positive: {rate(strike)}+{rate(shift)} not allowed")
    if not forward + shift > 0.0:
        qassert.fail(
            f"at the money forward rate + shift must be positive: {rate(forward)} {rate(shift)} not allowed"
        )
    if not expiry_time >= 0.0:
        qassert.fail(f"expiry time must be non-negative: {expiry_time:g} not allowed")
    validate_sabr_parameters(alpha, beta, nu, rho)
    return unsafe_shifted_sabr_volatility(
        strike, forward, expiry_time, alpha, beta, nu, rho, shift, volatility_type
    )


def shifted_sabr_smile(
    strikes: Sequence[float],
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
    shift: float,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> list[float]:
    """:func:`shifted_sabr_volatility` of every strike, in about half the time."""
    shifted = [strike + shift for strike in strikes]
    if not forward + shift > 0.0 or not expiry_time >= 0.0 or not all(k > 0.0 for k in shifted):
        # the function for one strike says what is wrong
        return [
            shifted_sabr_volatility(k, forward, expiry_time, alpha, beta, nu, rho, shift, volatility_type)
            for k in strikes
        ]
    validate_sabr_parameters(alpha, beta, nu, rho)
    return _unsafe_sabr_smile(
        shifted, forward + shift, expiry_time, alpha, beta, nu, rho, volatility_type
    )


def sabr_floch_kennedy_volatility(
    strike: float,
    forward: float,
    expiry_time: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> float:
    """Lognormal volatility of the expansion of Le Floc'h and Kennedy.

    # C++ parity: ``sabrFlochKennedyVolatility``. As in C++ nothing is checked,
    # and ``beta = 1`` or ``nu = 0`` gives NaN away from the forward.
    """
    m = divide(forward, strike)
    if not (m > 1.0025 or m < 0.9975):
        return _floch_kennedy_near_the_forward(strike, forward, expiry_time, alpha, beta, nu, rho)

    def y(k: float) -> float:
        return divide(-1.0, 1.0 - beta) * (power(forward, 1.0 - beta) - power(k, 1.0 - beta))

    def d_int(k: float) -> float:
        scaled = divide(nu, alpha) * y(k)
        root = sqrt(1.0 + divide(2.0 * rho * nu, alpha) * y(k) + scaled * scaled)
        return divide(1.0, nu) * log(divide(root - rho - scaled, 1.0 - rho))

    def d(k: float) -> float:
        scaled = nu * y(k)
        return sqrt(alpha * alpha + 2.0 * alpha * rho * nu * y(k) + scaled * scaled) * power(k, beta)

    integral = d_int(strike)
    omega0 = divide(log(m), integral)
    return (
        omega0
        * (
            1.0
            + divide(
                0.25 * rho * nu * alpha * (power(strike, beta) - power(forward, beta)),
                strike - forward,
            )
            * expiry_time
        )
        - divide(omega0, integral * integral)
        * (log(omega0) + 0.5 * log(divide(forward * strike, d(forward) * d(strike))))
        * expiry_time
    )


def _floch_kennedy_near_the_forward(
    k: float,
    f: float,
    t: float,
    alpha: float,
    beta: float,
    nu: float,
    rho: float,
) -> float:
    """# C++ parity: ``SabrFlochKennedyVolatility::taylorExpansion``."""
    f2 = f * f
    alpha2 = alpha * alpha
    rho2 = rho * rho
    b1 = -1 + beta
    b1_cubed = power(b1, 3)
    return (
        (
            alpha
            * power(f, -3 + beta)
            * (
                alpha2 * (b1 * b1) * power(f, 2 * beta) * t
                + 6 * alpha * beta * nu * power(f, 1 + beta) * rho * t
                + f2 * (24 + nu * nu * (2 - 3 * rho2) * t)
            )
        )
        / 24.0
        + divide(
            3 * alpha2 * alpha * b1_cubed * power(f, 3 * beta) * t
            + 3 * alpha2 * b1 * (-1 + 5 * beta) * nu * power(f, 1 + 2 * beta) * rho * t
            + nu * f2 * f * rho * (24 + nu * nu * (-4 + 3 * rho2) * t)
            + alpha * power(f, 2 + beta) * (24 * b1 + nu * nu * (2 * b1 + 3 * (1 + beta) * rho2) * t),
            48.0 * f2 * f2,
        )
        * (k - f)
        + divide(
            power(f, -5 - beta)
            * (
                alpha2 * alpha2 * b1_cubed * (-209 + 119 * beta) * power(f, 4 * beta) * t
                + 30
                * alpha2
                * alpha
                * b1
                * (9 + beta * (-37 + 18 * beta))
                * nu
                * power(f, 1 + 3 * beta)
                * rho
                * t
                - 30
                * alpha
                * nu
                * power(f, 3 + beta)
                * rho
                * (24 + nu * nu * (-4 * (1 + beta) + 3 * (1 + 2 * beta) * rho2) * t)
                + 10
                * alpha2
                * power(f, 2 + 2 * beta)
                * (
                    24 * (-4 + beta) * b1
                    + nu * nu * (2 * b1 * (-7 + 4 * beta) + 3 * (-4 + beta * (-7 + 5 * beta)) * rho2) * t
                )
                + nu * nu * f2 * f2 * (480 - 720 * rho2 + nu * nu * (-64 + 75 * rho2 * (4 - 3 * rho2)) * t)
            ),
            2880 * alpha,
        )
        * (k - f)
        * (k - f)
    )


def sabr_guess(
    k_m: float,
    vol_m: float,
    k_0: float,
    vol_0: float,
    k_p: float,
    vol_p: float,
    forward: float,
    expiry_time: float,
    beta: float,
    shift: float,
    volatility_type: VolatilityType,
) -> tuple[float, float, float, float]:
    """First guess ``(alpha, beta, nu, rho)`` for a calibration, with the ``beta`` given.

    # C++ parity: ``sabrGuess``, after Le Floc'h and Kennedy, "Explicit SABR
    # Calibration through Simple Expansions".

    ``k_0`` is the strike closest to the forward, ``k_m`` the one before and
    ``k_p`` the one after it. The guess matches the volatility, the skew and the
    curvature of these three.
    """
    f, b, t = forward, shift, expiry_time
    z_m = log(divide(k_m + b, f + b))
    z_0 = log(divide(k_0 + b, f + b))
    z_p = log(divide(k_p + b, f + b))

    w_m = divide(1.0, (z_m - z_0) * (z_m - z_p))
    w_0 = divide(1.0, (z_0 - z_m) * (z_0 - z_p))
    w_p = divide(1.0, (z_p - z_m) * (z_p - z_0))

    sigma_0 = z_0 * z_p * w_m * vol_m + z_m * z_p * w_0 * vol_0 + z_m * z_0 * w_p * vol_p
    sigma_1 = -(z_0 + z_p) * w_m * vol_m - (z_m + z_p) * w_0 * vol_0 - (z_m + z_0) * w_p * vol_p
    sigma_2 = 2 * w_m * vol_m + 2 * w_0 * vol_0 + 2 * w_p * vol_p

    if volatility_type == VolatilityType.ShiftedLognormal:
        skew = 2 * sigma_1 + (1 - beta) * sigma_0
        nu2 = (
            3 * sigma_0 * sigma_2 - 0.5 * ((1 - beta) * (1 - beta)) * sigma_0 * sigma_0 + 1.5 * (skew * skew)
        )
        if nu2 > 0.0:
            nu = sqrt(nu2)
            rho = (1 / nu) * skew
        else:
            rho = _sign(skew)
            nu = divide(1.0, rho) * skew
        alpha = sigma_0 * power(f + b, 1.0 - beta)
        c1 = divide((1 - beta) * (1 - beta) * t, 24 * power(f + b, 2 - 2 * beta))
    elif volatility_type == VolatilityType.Normal:
        inverse = divide(1.0, f + b)
        skew = 2 * sigma_1 - beta * sigma_0
        nu2 = (inverse * inverse) * (
            3 * sigma_0 * sigma_2
            - 0.5 * (beta * beta + beta) * (sigma_0 * sigma_0)
            - 3 * sigma_0 * (sigma_1 - 0.5 * beta * sigma_0)
            + 1.5 * (skew * skew)
        )
        if nu2 > 0.0:
            nu = sqrt(nu2)
            rho = divide(1.0, nu * (f + b)) * skew
        else:
            rho = _sign(inverse * skew)
            nu = divide(1.0, rho * (f + b)) * skew
        alpha = sigma_0 * power(f + b, -beta)
        c1 = divide((beta * beta - 2 * beta) * t, 24 * power(f + b, 2 - 2 * beta))
    else:
        qassert.fail(f"unknown volatility type: {volatility_type}")

    c2 = divide(rho * beta * nu * t, 4 * power(f + b, 1 - beta))
    c3 = 1 + ((2 - 3 * rho * rho) / 24) * nu * nu * t
    root = _smallest_positive_root(c1, c2, c3, -alpha)
    return (alpha if root is None else root), beta, nu, rho


def _smallest_positive_root(c1: float, c2: float, c3: float, c4: float) -> float | None:
    r1, r2, r3 = cubic_roots(c1, c2, c3, c4)
    if r1 > 0.0:
        return r1
    # without a third root, C++ looks at the first one only
    if not r3 > 0.0:
        return None
    return r2 if r2 > 0.0 else r3


def _sign(x: float) -> float:
    return 1.0 if x > 0.0 else -1.0 if x < 0.0 else 0.0


__all__ = [
    "sabr_floch_kennedy_volatility",
    "sabr_guess",
    "sabr_normal_volatility",
    "sabr_volatility",
    "shifted_sabr_volatility",
    "unsafe_sabr_lognormal_volatility",
    "unsafe_sabr_normal_volatility",
    "unsafe_sabr_volatility",
    "unsafe_shifted_sabr_volatility",
    "validate_sabr_parameters",
]
