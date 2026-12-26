"""Black 1976 formula family + Bachelier (normal) variant.

# C++ parity: ql/pricingengines/blackformula.{hpp,cpp} (v1.44.1).

Module-level free functions (matches C++ — no class wrapper):

* ``black_formula`` — lognormal Black-76 option value.
* ``black_formula_implied_std_dev`` — Newton-safe implied std dev
  given a target price.
* ``black_formula_implied_std_dev_approximation`` — closed-form initial
  guess for the solver above (Brenner-Subrahmanyan / Corrado-Miller).
* ``black_formula_implied_std_dev_approximation_rs`` / ``..._chambers`` —
  other closed-form approximations.
* ``black_formula_implied_std_dev_li_rs`` — implied std dev by successive
  over-relaxation.
* ``black_formula_cash_itm_probability`` / ``..._asset_...`` — N(d2) and
  N(d1), with ``bachelier_black_formula_asset_itm_probability``.
* ``black_formula_std_dev_derivative`` — derivative wrt std dev
  (Black vega without ``sqrt(T)``).
* ``black_formula_vol_derivative`` — Black vega (derivative wrt vol).
* ``bachelier_black_formula`` — Bachelier (normal model) option value.
* ``bachelier_black_formula_std_dev_derivative`` — Bachelier vega
  without ``sqrt(T)``.
* ``bachelier_black_formula_implied_vol`` — exact Bachelier implied
  volatility (Jaeckel 2017 algorithm); ``..._choi`` is the approximation
  of Choi, Kim and Kwak.

The ``std_dev`` argument is the *cumulative* standard deviation, i.e.
``volatility * sqrt(time_to_maturity)`` — not the annualized vol.

The C++ overloads that take a ``shared_ptr<PlainVanillaPayoff>`` instead of
option type and strike are left out: callers can unwrap the payoff.
"""

from __future__ import annotations

import math
from typing import Final

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.closeness import close, close_enough
from pquantlib.math.constants import M_2_PI, M_PI_2, M_SQRT2, M_SQRTPI, QL_EPSILON
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
    MaddockCumulativeNormal,
)
from pquantlib.math.distributions.inverse_cumulative_normal import MaddockInverseCumulativeNormal
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.ieee import divide, log, sqrt
from pquantlib.math.solvers1d.newton_safe import NewtonSafe
from pquantlib.payoffs import OptionType

_PHI: Final[CumulativeNormalDistribution] = CumulativeNormalDistribution()
_SQRT_2PI: Final[float] = ieee.sqrt(2.0 * math.pi)


def _check_parameters(strike: float, forward: float, displacement: float) -> None:
    # the messages take longer than the checks, and this is called for each point of a grid
    if not displacement >= 0.0:
        qassert.fail(f"displacement ({displacement:g}) must be non-negative")
    if not strike + displacement >= 0.0:
        qassert.fail(f"strike + displacement ({strike:g} + {displacement:g}) must be non-negative")
    if not forward + displacement > 0.0:
        qassert.fail(f"forward + displacement ({forward:g} + {displacement:g}) must be positive")


# --- Black 1976 lognormal -----------------------------------------------


def black_formula(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Black 1976 option value.

    # C++ parity: blackformula.cpp ``blackFormula(Option::Type, ...)``.

    ``std_dev`` is the cumulative standard deviation,
    ``volatility * sqrt(time_to_maturity)``.
    """
    _check_parameters(strike, forward, displacement)
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    sign = int(option_type)

    if std_dev == 0.0:
        return max((forward - strike) * sign, 0.0) * discount

    forward = forward + displacement
    strike = strike + displacement

    # Since displacement is non-negative, strike==0 iff displacement==0.
    if strike == 0.0:
        return forward * discount if option_type == OptionType.Call else 0.0

    d1 = ieee.log(forward / strike) / std_dev + 0.5 * std_dev
    d2 = d1 - std_dev
    nd1 = _PHI(sign * d1)
    nd2 = _PHI(sign * d2)
    result = discount * sign * (forward * nd1 - strike * nd2)
    if not result >= 0.0:
        qassert.fail(
            f"negative value ({result:g}) for {std_dev:g} stdDev, {option_type} option, "
            f"{strike:g} strike , {forward:g} forward"
        )
    return result


def black_formula_std_dev_derivative(
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Black derivative wrt ``std_dev`` (Black vega without ``sqrt(T)``).

    # C++ parity: ``blackFormulaStdDevDerivative``.
    """
    _check_parameters(strike, forward, displacement)
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    forward = forward + displacement
    strike = strike + displacement

    if std_dev == 0.0 or strike == 0.0:
        return 0.0

    d1 = ieee.log(forward / strike) / std_dev + 0.5 * std_dev
    return discount * forward * _PHI.derivative(d1)


def black_formula_vol_derivative(
    strike: float,
    forward: float,
    std_dev: float,
    ttm: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Black derivative wrt volatility (Black vega).

    # C++ parity: ``blackFormulaVolDerivative`` —
    # ``stdDevDerivative * sqrt(ttm)``.
    """
    return black_formula_std_dev_derivative(
        strike, forward, std_dev, discount, displacement
    ) * ieee.sqrt(ttm)


def black_formula_std_dev_second_derivative(
    strike: float,
    forward: float,
    std_dev: float,
    discount: float,
    displacement: float,
) -> float:
    """Second Black derivative wrt ``std_dev``.

    # C++ parity: ``blackFormulaStdDevSecondDerivative``.
    """
    _check_parameters(strike, forward, displacement)
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    forward = forward + displacement
    strike = strike + displacement

    if std_dev == 0.0 or strike == 0.0:
        return 0.0

    d1 = ieee.log(forward / strike) / std_dev + 0.5 * std_dev
    d1p = divide(-ieee.log(forward / strike), std_dev * std_dev) + 0.5
    return discount * forward * NormalDistribution().derivative(d1) * d1p


def _zero_vol_forward_derivative(
    option_type: OptionType, strike: float, forward: float, discount: float
) -> float:
    """``stdDev == 0`` branch shared by both forward-derivative formulas.

    # C++ parity: blackformula.cpp:124-125 and :746-747 —
    # ``sign * std::max(1.0 * boost::math::sign((forward - strike) * sign),
    #                   0.0) * discount``.
    # ``boost::math::sign(0) == 0``, so an exactly at-the-money zero-vol
    # forward derivative is 0, not +/-discount.
    """
    sign = int(option_type)
    moneyness = (forward - strike) * sign
    unit = 0.0 if moneyness == 0.0 else math.copysign(1.0, moneyness)
    return sign * max(unit, 0.0) * discount


def black_formula_forward_derivative(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Black derivative wrt the forward (Black delta on the forward).

    # C++ parity: ``blackFormulaForwardDerivative(Option::Type, ...)``
    # (blackformula.cpp:109-136, v1.44.1).
    """
    _check_parameters(strike, forward, displacement)
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    sign = int(option_type)

    if std_dev == 0.0:
        return _zero_vol_forward_derivative(option_type, strike, forward, discount)

    forward = forward + displacement
    strike = strike + displacement

    # Since displacement is non-negative, strike == 0 iff displacement == 0.
    if strike == 0.0:
        return discount if option_type == OptionType.Call else 0.0

    d1 = ieee.log(forward / strike) / std_dev + 0.5 * std_dev
    return sign * _PHI(sign * d1) * discount


def bachelier_black_formula_forward_derivative(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
) -> float:
    """Bachelier derivative wrt the forward.

    # C++ parity: ``bachelierBlackFormulaForwardDerivative``
    # (blackformula.cpp:746-759, v1.44.1).

    Unlike the lognormal variant there is no ``checkParameters`` call —
    the normal model happily takes negative forwards and strikes.
    """
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    sign = int(option_type)
    if std_dev == 0.0:
        return _zero_vol_forward_derivative(option_type, strike, forward, discount)

    h = (forward - strike) * sign / std_dev
    return sign * _PHI(h) * discount


def black_formula_implied_std_dev_approximation(
    option_type: OptionType,
    strike: float,
    forward: float,
    black_price: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Brenner-Subrahmanyan / Corrado-Miller approximate implied std dev.

    # C++ parity: ``blackFormulaImpliedStdDevApproximation``.

    Provides a robust starting point for ``black_formula_implied_std_dev``.
    """
    _check_parameters(strike, forward, displacement)
    qassert.require(black_price >= 0.0, f"blackPrice ({black_price:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    f = forward + displacement
    k = strike + displacement

    if k == f:
        # Brenner-Subrahmanyan / Feinstein ATM approximation.
        std_dev = black_price / discount * _SQRT_2PI / f
    else:
        moneyness_delta = int(option_type) * (f - k)
        moneyness_delta_2 = moneyness_delta / 2.0
        temp = black_price / discount - moneyness_delta_2
        moneyness_delta_pi = moneyness_delta * moneyness_delta / math.pi
        temp2 = temp * temp - moneyness_delta_pi
        temp2 = max(temp2, 0.0)
        temp2 = ieee.sqrt(temp2)
        temp += temp2
        temp *= _SQRT_2PI
        std_dev = temp / (f + k)

    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    return std_dev


def black_formula_implied_std_dev_chambers(
    option_type: OptionType,
    strike: float,
    forward: float,
    black_price: float,
    black_atm_price: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Approximate implied std dev from the prices at the strike and at the money.

    # C++ parity: ``blackFormulaImpliedStdDevChambers``.
    """
    _check_parameters(strike, forward, displacement)
    qassert.require(black_price >= 0.0, f"blackPrice ({black_price:g}) must be non-negative")
    qassert.require(black_atm_price >= 0.0, f"blackAtmPrice ({black_atm_price:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    forward = forward + displacement
    strike = strike + displacement
    black_price /= discount
    black_atm_price /= discount

    # Brenner-Subrahmanyam formula
    s0 = M_SQRT2 * M_SQRTPI * black_atm_price / forward
    dc = black_price - black_formula(option_type, strike, forward, s0, 1.0, 0.0)

    if close(dc, 0.0):
        std_dev = s0
    else:
        d1 = black_formula_std_dev_derivative(strike, forward, s0, 1.0, 0.0)
        d2 = black_formula_std_dev_second_derivative(strike, forward, s0, 1.0, 0.0)
        ds = 0.0
        tmp = d1 * d1 + 2.0 * d2 * dc
        if abs(d2) > 1e-10 and tmp >= 0.0:
            ds = (-d1 + ieee.sqrt(tmp)) / d2  # second order approximation
        elif abs(d1) > 1e-10:
            ds = dc / d1  # first order approximation
        std_dev = s0 + ds

    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    return std_dev


def _af(x: float) -> float:
    sign = 0.0 if x == 0.0 else math.copysign(1.0, x)
    return 0.5 * (1.0 + sign * sqrt(1.0 - ieee.exp(-M_2_PI * x * x)))


def _sqrt_difference(gamma: float, y: float) -> float:
    return sqrt(gamma + y) - sqrt(gamma - y) if math.isfinite(gamma) else 0.0


def black_formula_implied_std_dev_approximation_rs(
    option_type: OptionType,
    strike: float,
    forward: float,
    black_price: float,
    discount: float = 1.0,
    displacement: float = 0.0,
) -> float:
    """Radoicic and Stefanica's explicit approximation; zero for a price without time value.

    # C++ parity: ``blackFormulaImpliedStdDevApproximationRS``, blackformula.cpp:256-323 (v1.44.1).
    """
    _check_parameters(strike, forward, displacement)
    qassert.require(black_price >= 0.0, f"blackPrice ({black_price:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    call = option_type == OptionType.Call
    forward = forward + displacement
    strike = strike + displacement

    ey = divide(forward, strike)
    ey2 = ey * ey
    y = ieee.log(ey)
    alpha = divide(black_price, strike * discount)
    r = 2 * alpha + (-ey + 1.0 if call else ey - 1.0)
    r2 = r * r

    a = ieee.exp((1.0 - M_2_PI) * y)
    a_ = a - divide(1.0, a)
    a_ = a_ * a_
    b = ieee.exp(M_2_PI * y)
    b_ = 4.0 * (b + divide(1.0, b)) - 2 * strike / forward * (a + divide(1.0, a)) * (ey2 + 1 - r2)
    # at the intrinsic value this is zero, and rounding can take it below
    c = max(0.0, divide((r2 - (ey - 1) * (ey - 1)) * ((ey + 1) * (ey + 1) - r2), ey2))

    beta = divide(2 * c, b_ + sqrt(b_ * b_ + 4 * a_ * c))
    gamma = -M_PI_2 * log(beta)

    if y >= 0.0:
        m0 = (
            strike
            * discount
            * (ey * _af(ieee.sqrt(2 * y)) - 0.5 if call else 0.5 - ey * _af(-ieee.sqrt(2 * y)))
        )
        if black_price <= m0:
            return _sqrt_difference(gamma, y)
        return sqrt(gamma + y) + sqrt(gamma - y)
    m0 = (
        strike
        * discount
        * (0.5 * ey - _af(-ieee.sqrt(-2 * y)) if call else _af(ieee.sqrt(-2 * y)) - 0.5 * ey)
    )
    if black_price <= m0:
        return _sqrt_difference(gamma, -y)
    return sqrt(gamma + y) + sqrt(gamma - y)


class _BlackImpliedStdDevHelper:
    """Functor for the implied-std-dev Newton-safe solver.

    # C++ parity: anonymous-namespace ``BlackImpliedStdDevHelper`` in
    # ``blackformula.cpp``.
    """

    def __init__(
        self,
        option_type: OptionType,
        strike: float,
        forward: float,
        undiscounted_black_price: float,
        displacement: float = 0.0,
    ) -> None:
        _check_parameters(strike, forward, displacement)
        qassert.require(
            undiscounted_black_price >= 0.0,
            f"undiscounted Black price ({undiscounted_black_price:g}) must be non-negative",
        )
        sign = int(option_type)
        self._half_option_type: float = 0.5 * sign
        self._signed_strike: float = sign * (strike + displacement)
        self._signed_forward: float = sign * (forward + displacement)
        self._undiscounted_black_price: float = undiscounted_black_price
        self._signed_moneyness: float = sign * ieee.log(divide(forward + displacement, strike + displacement))

    def __call__(self, std_dev: float) -> float:
        if std_dev == 0.0:
            return (
                max(self._signed_forward - self._signed_strike, 0.0)
                - self._undiscounted_black_price
            )
        temp = self._half_option_type * std_dev
        d = self._signed_moneyness / std_dev
        signed_d1 = d + temp
        signed_d2 = d - temp
        result = self._signed_forward * _PHI(signed_d1) - self._signed_strike * _PHI(signed_d2)
        # Numerical inaccuracies can yield a slightly negative answer.
        return max(0.0, result) - self._undiscounted_black_price

    def derivative(self, std_dev: float) -> float:
        signed_d1 = self._signed_moneyness / std_dev + self._half_option_type * std_dev
        return self._signed_forward * _PHI.derivative(signed_d1)


def black_formula_implied_std_dev(
    option_type: OptionType,
    strike: float,
    forward: float,
    black_price: float,
    discount: float = 1.0,
    displacement: float = 0.0,
    guess: float | None = None,
    accuracy: float = 1.0e-6,
    max_iterations: int = 100,
) -> float:
    """Newton-safe implied standard deviation.

    # C++ parity: ``blackFormulaImpliedStdDev``.

    Solves ``black_formula(option_type, strike, forward, x, discount,
    displacement) == black_price`` for ``x``. Uses Newton-safe with
    the Brenner-Subrahmanyan / Corrado-Miller approximation as the
    initial guess.
    """
    _check_parameters(strike, forward, displacement)
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")
    qassert.require(black_price >= 0.0, f"option price ({black_price:g}) must be non-negative")

    # Check the price of the "other" option implied by put-call parity.
    other_option_price = black_price - int(option_type) * (forward - strike) * discount
    qassert.require(
        other_option_price >= 0.0,
        f"negative {OptionType(-1 * int(option_type))} price ({other_option_price:g}) "
        f"implied by put-call parity. No solution exists for "
        f"{option_type} strike {strike:g}, forward {forward:g}, price {black_price:g}, "
        f"deflator {discount:g}",
    )

    # Solve for the OTM option (greater vega/price ratio, more robust).
    if option_type == OptionType.Put and strike > forward:
        option_type = OptionType.Call
        black_price = other_option_price
    if option_type == OptionType.Call and strike < forward:
        option_type = OptionType.Put
        black_price = other_option_price

    strike = strike + displacement
    forward = forward + displacement

    if guess is None:
        # C++ adds the displacement a second time here; the accuracy leaves the guess visible in the result
        guess = black_formula_implied_std_dev_approximation(
            option_type, strike, forward, black_price, discount, displacement
        )
    else:
        qassert.require(guess >= 0.0, f"stdDev guess ({guess:g}) must be non-negative")

    # The solver bracket is [0, 24] = 300% * sqrt(60).
    f = _BlackImpliedStdDevHelper(option_type, strike, forward, black_price / discount)
    solver = NewtonSafe()
    solver.set_max_evaluations(max_iterations)
    std_dev = solver.solve(f, accuracy, guess, 0.0, 24.0)
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    return std_dev


def _lirs_np(x: float, v: float) -> float:
    return _PHI(divide(x, v) + 0.5 * v)


def _lirs_nm(x: float, v: float) -> float:
    return ieee.exp(-x) * _PHI(divide(x, v) - 0.5 * v)


def _lirs_phi(x: float, v: float) -> float:
    ax = 2 * abs(x)
    v2 = v * v
    return divide(v2 - ax, v2 + ax)


def _lirs_g(v: float, x: float, cs: float, w: float) -> float:
    q = (cs + _lirs_nm(x, v) + w * _lirs_np(x, v)) / (1 + w)
    # Boost refuses these arguments, and so ends the iteration in C++
    qassert.require(0.0 < q < 1.0, f"no quantile of the normal distribution for {q:g}")
    k = MaddockInverseCumulativeNormal()(q)
    return k + ieee.sqrt(k * k + 2 * abs(x))


def black_formula_implied_std_dev_li_rs(
    option_type: OptionType,
    strike: float,
    forward: float,
    black_price: float,
    discount: float = 1.0,
    displacement: float = 0.0,
    guess: float | None = None,
    omega: float = 1.0,
    accuracy: float = 1.0e-6,
    max_iterations: int = 100,
) -> float:
    """Implied std dev by Li's successive over-relaxation, starting from Radoicic and Stefanica's approximation.

    # C++ parity: ``blackFormulaImpliedStdDevLiRS``.
    """
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")
    qassert.require(black_price >= 0.0, f"option price ({black_price:g}) must be non-negative")

    strike = strike + displacement
    forward = forward + displacement

    if guess is None:
        # C++ adds the displacement a second time here
        guess = black_formula_implied_std_dev_approximation_rs(
            option_type, strike, forward, black_price, discount, displacement
        )
    else:
        qassert.require(guess >= 0.0, f"stdDev guess ({guess:g}) must be non-negative")

    x = log(divide(forward, strike))
    cs = divide(black_price, forward * discount)
    if option_type == OptionType.Put:
        cs = cs + 1.0 - divide(strike, forward)
    qassert.require(cs >= 0.0, f"normalized call price ({cs:g}) must be positive")

    if x > 0:
        # use in-out duality
        cs = divide(forward, strike) * cs + 1.0 - divide(forward, strike)
        qassert.require(cs >= 0.0, "negative option price from in-out duality")
        x = -x

    if cs == 0.0:
        return 0.0

    n_iter = 0
    vkp1 = guess
    while True:
        vk = vkp1
        alpha_k = divide(1 + omega, 1 + _lirs_phi(x, vk))
        vkp1 = alpha_k * _lirs_g(vk, x, cs, omega) + (1 - alpha_k) * vk
        dv = abs(vkp1 - vk)
        n_iter += 1
        if not (dv > accuracy and n_iter < max_iterations):
            break

    qassert.require(dv <= accuracy, "max iterations exceeded")
    qassert.require(vk >= 0.0, f"stdDev ({vk:g}) must be non-negative")
    return vk


def black_formula_cash_itm_probability(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    displacement: float = 0.0,
) -> float:
    """Probability of ending in the money under the forward measure, N(d2) for a call.

    # C++ parity: ``blackFormulaCashItmProbability``.
    """
    _check_parameters(strike, forward, displacement)
    sign = int(option_type)
    if std_dev == 0.0:
        return 1.0 if forward * sign > strike * sign else 0.0

    forward = forward + displacement
    strike = strike + displacement
    if strike == 0.0:
        return 1.0 if option_type == OptionType.Call else 0.0
    d2 = ieee.log(forward / strike) / std_dev - 0.5 * std_dev
    return _PHI(sign * d2)


def black_formula_asset_itm_probability(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    displacement: float = 0.0,
) -> float:
    """Probability of ending in the money under the asset measure, N(d1) for a call.

    # C++ parity: ``blackFormulaAssetItmProbability``.
    """
    _check_parameters(strike, forward, displacement)
    sign = int(option_type)
    if std_dev == 0.0:
        return 1.0 if forward * sign > strike * sign else 0.0

    forward = forward + displacement
    strike = strike + displacement
    if strike == 0.0:
        return 1.0 if option_type == OptionType.Call else 0.0
    d1 = ieee.log(forward / strike) / std_dev + 0.5 * std_dev
    return _PHI(sign * d1)


# --- Bachelier (normal) variant -----------------------------------------


def bachelier_black_formula(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
) -> float:
    """Bachelier (normal) option value.

    # C++ parity: ``bachelierBlackFormula``.

    Bachelier model uses *absolute* volatility; ``std_dev`` is
    ``absolute_vol * sqrt(time_to_maturity)``.
    """
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    sign = int(option_type)
    d = (forward - strike) * sign
    if std_dev == 0.0:
        return discount * max(d, 0.0)
    h = d / std_dev
    result = discount * (std_dev * _PHI.derivative(h) + d * _PHI(h))
    if not result >= 0.0:
        qassert.fail(
            f"negative value ({result:g}) for {std_dev:g} stdDev, {option_type} option, "
            f"{strike:g} strike , {forward:g} forward"
        )
    return result


def bachelier_black_formula_std_dev_derivative(
    strike: float,
    forward: float,
    std_dev: float,
    discount: float = 1.0,
) -> float:
    """Bachelier derivative wrt ``std_dev``.

    # C++ parity: ``bachelierBlackFormulaStdDevDerivative``.
    """
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    if not discount > 0.0:
        qassert.fail(f"discount ({discount:g}) must be positive")

    if std_dev == 0.0:
        return 0.0
    d1 = (forward - strike) / std_dev
    return discount * _PHI.derivative(d1)


# --- Bachelier implied vol (exact, Jaeckel 2017) ------------------------

def _phi_tilde(x: float) -> float:
    """``PhiTilde(x) = Phi(x) + phi(x)/x``, with Boost's Phi, which stays exact far below zero."""
    return MaddockCumulativeNormal()(x) + divide(_PHI.derivative(x), x)


def _inverse_phi_tilde(phi_tilde_star: float) -> float:
    """Jaeckel inverse of PhiTilde at a negative argument.

    # C++ parity: ``inversePhiTilde`` (anonymous-namespace) in
    # ``blackformula.cpp``.
    """
    qassert.require(
        phi_tilde_star < 0.0,
        f"inversePhiTilde({phi_tilde_star:g}): negative argument required",
    )
    if phi_tilde_star < -0.001882039271:
        g = 1.0 / (phi_tilde_star - 0.5)
        xibar = (
            0.032114372355
            - g * g * (0.016969777977 - g * g * (2.6207332461e-3 - 9.6066952861e-5 * g * g))
        ) / (
            1.0
            - g * g * (0.6635646938 - g * g * (0.14528712196 - 0.010472855461 * g * g))
        )
        xbar = g * (0.3989422804014326 + xibar * g * g)
    else:
        h = ieee.sqrt(-ieee.log(-phi_tilde_star))
        xbar = (
            9.4883409779 - h * (9.6320903635 - h * (0.58556997323 + 2.1464093351 * h))
        ) / (1.0 - h * (0.65174820867 + h * (1.5120247828 + 6.6437847132e-5 * h)))
    q = (_phi_tilde(xbar) - phi_tilde_star) / _PHI.derivative(xbar)
    xstar = xbar + 3.0 * q * xbar * xbar * (2.0 - q * xbar * (2.0 + xbar * xbar)) / (
        6.0
        + q
        * xbar
        * (-12.0 + xbar * (6.0 * q + xbar * (-6.0 + q * xbar * (3.0 + xbar * xbar))))
    )
    return xstar


def bachelier_black_formula_implied_vol(
    option_type: OptionType,
    strike: float,
    forward: float,
    ttm: float,
    bachelier_price: float,
    discount: float = 1.0,
) -> float:
    """Bachelier exact implied (annualized) volatility (Jaeckel 2017).

    # C++ parity: ``bachelierBlackFormulaImpliedVol``.

    Returns the *annualized* volatility (not the cumulative std dev).
    """
    theta = 1.0 if option_type == OptionType.Call else -1.0
    bachelier_price = divide(bachelier_price, discount)

    if close_enough(strike, forward):
        return divide(bachelier_price, sqrt(ttm) * _PHI.derivative(0.0))

    intrinsic_value = max(theta * (forward - strike), 0.0)
    time_value = bachelier_price - intrinsic_value
    # the difference of two close numbers is mostly rounding, so the numbers themselves are compared
    if close_enough(bachelier_price, intrinsic_value):
        return 0.0
    qassert.require(
        time_value > 0.0,
        f"bachelierBlackFormulaImpliedVolExact(theta={theta:g},strike={strike:g},"
        f"forward={forward:g},tte={ttm:g},price={bachelier_price:g}): "
        f"option price implies negative time value ({time_value:g})",
    )

    phi_tilde_star = -abs(time_value / (strike - forward))
    xstar = _inverse_phi_tilde(phi_tilde_star)
    return abs(divide(strike - forward, xstar * sqrt(ttm)))


_CHOI_A: Final[tuple[float, ...]] = (
    3.994961687345134e-1,
    2.100960795068497e1,
    4.980340217855084e1,
    5.988761102690991e2,
    1.848489695437094e3,
    6.106322407867059e3,
    2.493415285349361e4,
    1.266458051348246e4,
)
_CHOI_B: Final[tuple[float, ...]] = (
    1.000000000000000e0,
    4.990534153589422e1,
    3.093573936743112e1,
    1.495105008310999e3,
    1.323614537899738e3,
    1.598919697679745e4,
    2.392008891720782e4,
    3.608817108375034e3,
    -2.067719486400926e2,
    1.174240599306013e1,
)


def _choi_h(eta: float) -> float:
    qassert.require(eta >= 0.0, f"eta ({eta:g}) must be non-negative")
    num = 0.0
    for coefficient in reversed(_CHOI_A):
        num = coefficient + eta * num
    den = 0.0
    for coefficient in reversed(_CHOI_B):
        den = coefficient + eta * den
    return ieee.sqrt(eta) * (num / den)


def bachelier_black_formula_implied_vol_choi(
    option_type: OptionType,
    strike: float,
    forward: float,
    ttm: float,
    bachelier_price: float,
    discount: float = 1.0,
) -> float:
    """Bachelier implied (annualized) volatility by the rational approximation of Choi, Kim and Kwak.

    # C++ parity: ``bachelierBlackFormulaImpliedVolChoi``.
    """
    qassert.require(ttm > 0.0, f"tte ({ttm:g}) must be positive")

    forward_premium = divide(bachelier_price, discount)
    if option_type == OptionType.Call:
        straddle_premium = 2.0 * forward_premium - (forward - strike)
    else:
        straddle_premium = 2.0 * forward_premium + (forward - strike)

    nu = divide(forward - strike, straddle_premium)
    qassert.require(nu < 1.0 or close_enough(nu, 1.0), f"nu ({nu:g}) must be <= 1.0")
    qassert.require(nu > -1.0 or close_enough(nu, -1.0), f"nu ({nu:g}) must be >= -1.0")

    nu = max(-1.0 + QL_EPSILON, min(nu, 1.0 - QL_EPSILON))

    # nu / arctanh(nu) -> 1 as nu -> 0
    eta = 1.0 if abs(nu) < ieee.sqrt(QL_EPSILON) else nu / ieee.atanh(nu)
    return ieee.sqrt(math.pi / (2 * ttm)) * straddle_premium * _choi_h(eta)


def bachelier_black_formula_asset_itm_probability(
    option_type: OptionType,
    strike: float,
    forward: float,
    std_dev: float,
) -> float:
    """Probability of ending in the money in the Bachelier model.

    # C++ parity: ``bachelierBlackFormulaAssetItmProbability``.
    """
    if not std_dev >= 0.0:
        qassert.fail(f"stdDev ({std_dev:g}) must be non-negative")
    d = (forward - strike) * int(option_type)
    if std_dev == 0.0:
        return 1.0 if d > 0.0 else 0.0
    return _PHI(d / std_dev)


__all__ = [
    "bachelier_black_formula",
    "bachelier_black_formula_asset_itm_probability",
    "bachelier_black_formula_forward_derivative",
    "bachelier_black_formula_implied_vol",
    "bachelier_black_formula_implied_vol_choi",
    "bachelier_black_formula_std_dev_derivative",
    "black_formula",
    "black_formula_asset_itm_probability",
    "black_formula_cash_itm_probability",
    "black_formula_forward_derivative",
    "black_formula_implied_std_dev",
    "black_formula_implied_std_dev_approximation",
    "black_formula_implied_std_dev_approximation_rs",
    "black_formula_implied_std_dev_chambers",
    "black_formula_implied_std_dev_li_rs",
    "black_formula_std_dev_derivative",
    "black_formula_std_dev_second_derivative",
    "black_formula_vol_derivative",
]
