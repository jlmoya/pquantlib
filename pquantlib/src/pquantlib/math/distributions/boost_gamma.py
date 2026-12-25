# (C) Copyright John Maddock 2006-7, 2013-20.
# (C) Copyright Paul A. Bristow 2007, 2013-14.
# (C) Copyright Nikhar Agrawal 2013-14.
# (C) Copyright Christopher Kormanyos 2013-14, 2020, 2024.
#
# Python port of the gamma functions in Boost.Math (boost/math/special_functions/gamma.hpp, lanczos.hpp,
# detail/igamma_large.hpp, detail/igamma_inverse.hpp and detail/lgamma_small.hpp).
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's gamma functions for positive shapes, in double precision.

C++ QuantLib takes them from Boost where it needs more accuracy than its own ``GammaFunction`` and
``incompleteGammaFunction`` have.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Final

from pquantlib import qassert
from pquantlib.math.distributions.boost_erf import erfc, erfc_inv

_EPSILON: Final = sys.float_info.epsilon
_ROOT_EPSILON: Final = math.sqrt(_EPSILON)
_MIN_NORMAL: Final = sys.float_info.min
_EULER: Final = 0.57721566490153286061
_LOG_MAX: Final = 709.0
_LOG_MIN: Final = -708.0
_MAX_TERMS: Final = 1000000

# Lanczos approximation with 13 terms.
_G: Final = 6.02468004077673
_LANCZOS: Final = (
    23531376880.41076,
    42919803642.6491,
    35711959237.35567,
    17921034426.03721,
    6039542586.352028,
    1439720407.3117216,
    248874557.86205417,
    31426415.585400194,
    2876370.6289353725,
    186056.26539522348,
    8071.672002365816,
    210.82427775157936,
    2.5066282746310002,
)
_LANCZOS_SCALED: Final = (
    56906521.913471565,
    103794043.11634454,
    86363131.2881386,
    43338889.32467614,
    14605578.087685067,
    3481712.154980646,
    601859.6171681099,
    75999.29304014542,
    6955.999602515376,
    449.9445569063168,
    19.519927882476175,
    0.5098416655656676,
    0.006061842346248907,
)
_LANCZOS_DENOMINATOR: Final = (
    0.0,
    39916800.0,
    120543840.0,
    150917976.0,
    105258076.0,
    45995730.0,
    13339535.0,
    2637558.0,
    357423.0,
    32670.0,
    1925.0,
    66.0,
    1.0,
)
# Logarithm of gamma between 2 and 3, 1 and 1.5, 1.5 and 2: y + p(x) / q(x).
_SMALL_Y: Final = (
    0.15896368026733398,
    0.5281534194946289,
    0.45201730728149414,
)
# Temme's expansion for large shapes: polynomials in z, one for each power of 1/a.
_TEMME: Final = (
    (
        -0.3333333333333333,
        0.08333333333333333,
        -0.014814814814814815,
        0.0011574074074074073,
        0.0003527336860670194,
        -0.0001787551440329218,
        3.919263178522438e-05,
        -2.1854485106799924e-06,
        -1.85406221071516e-06,
        8.296711340953087e-07,
        -1.7665952736826078e-07,
        6.707853543401498e-09,
        1.0261809784240309e-08,
        -4.382036018453353e-09,
        9.14769958223679e-10,
    ),
    (
        -0.001851851851851852,
        -0.003472222222222222,
        0.0026455026455026454,
        -0.0009902263374485596,
        0.00020576131687242798,
        -4.018775720164609e-07,
        -1.8098550334489977e-05,
        7.64916091608111e-06,
        -1.6120900894563446e-06,
        4.647127802807434e-09,
        1.378633446915721e-07,
        -5.752545603517705e-08,
        1.1951628599778148e-08,
    ),
    (
        0.004133597883597883,
        -0.0026813271604938273,
        0.0007716049382716049,
        2.0093878600823047e-06,
        -0.00010736653226365161,
        5.2923448829120125e-05,
        -1.2760635188618728e-05,
        3.423578734096138e-08,
        1.3721957309062932e-06,
        -6.298992138380055e-07,
        1.4280614206064242e-07,
    ),
    (
        0.0006494341563786008,
        0.00022947209362139917,
        -0.0004691894943952557,
        0.00026772063206283885,
        -7.561801671883977e-05,
        -2.396505113867297e-07,
        1.1082654115347302e-05,
        -5.6749528269915965e-06,
        1.4230900732435883e-06,
    ),
    (
        -0.0008618882909167117,
        0.0007840392217200666,
        -0.0002990724803031902,
        -1.4638452578843418e-06,
        6.641498215465122e-05,
        -3.968365047179435e-05,
        1.1375726970678419e-05,
    ),
    (
        -0.00033679855336635813,
        -6.972813758365858e-05,
        0.0002772753244959392,
        -0.00019932570516188847,
        6.797780477937208e-05,
        1.419062920643967e-07,
        -1.3594048189768693e-05,
        8.018470256334202e-06,
        -2.291481176508095e-06,
    ),
    (
        0.0005313079364639922,
        -0.0005921664373536939,
        0.0002708782096718045,
        7.902353232660328e-07,
        -8.153969367561969e-05,
        5.61168275310625e-05,
        -1.8329116582843375e-05,
    ),
    (
        0.00034436760689237765,
        5.171790908260592e-05,
        -0.00033493161081142234,
        0.0002812695154763237,
        -0.00010976582244684731,
    ),
    (
        -0.0006526239185953094,
        0.0008394987206720873,
        -0.000438297098541721,
    ),
    (-0.0005967612901927463,),
)
_SMALL_P: Final = (
    (
        -0.01803556856784494,
        0.02512664961998968,
        0.049410315156753225,
        0.0172491608709614,
        -0.0002594535632054381,
        -0.0005410098692152044,
        -3.245886498259485e-05,
    ),
    (
        0.04906224540690395,
        -0.09691175301595212,
        -0.4149833583594954,
        -0.4065671242119384,
        -0.1584135863906922,
        -0.024014982064857155,
        -0.0010034668769627955,
    ),
    (
        -0.029232972183027003,
        0.14421626775719232,
        -0.14244039073863127,
        0.05428096940550536,
        -0.008505359768683364,
        0.0004311713426792973,
    ),
)
_SMALL_Q: Final = (
    (
        1.0,
        1.962029871977952,
        1.4801966942423133,
        0.5413914320717209,
        0.09885042511280101,
        0.008213096746488934,
        0.00022493629192211576,
        -2.2335276320861708e-07,
    ),
    (
        1.0,
        3.0234982984646304,
        3.4873958536072385,
        1.9141558827442668,
        0.5071377386143635,
        0.05770397226904519,
        0.001957681026011072,
    ),
    (
        1.0,
        -1.5016935605448505,
        0.846973248876495,
        -0.22009515181499575,
        0.02558279715597587,
        -0.0010066679553914337,
        -8.271935218912905e-07,
    ),
)


def lgamma(z: float) -> float:
    """``boost::math::lgamma`` for positive arguments."""
    qassert.require(z > 0.0, "argument of lgamma must be positive")
    if z < _ROOT_EPSILON:
        return -math.log(z) if 4.0 * z < _EPSILON else math.log(1.0 / z - _EULER)
    if z < 15.0:
        return _lgamma_small(z, z - 1.0, z - 2.0)
    if z < 100.0:
        return math.log(tgamma(z))
    result = (math.log(z + _G - 0.5) - 1.0) * (z - 0.5)
    if result * _EPSILON < 20.0:
        result += math.log(_lanczos(_LANCZOS_SCALED, z))
    return result


def gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function."""
    return _incomplete(a, x, False)


def gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function."""
    return _incomplete(a, x, True)


def gamma_p_derivative(a: float, x: float) -> float:
    """Derivative of :func:`gamma_p` by x, the density of the gamma distribution."""
    qassert.require(a > 0.0, "shape of the incomplete gamma function must be positive")
    qassert.require(x >= 0.0, "argument of the incomplete gamma function must not be negative")
    if x == 0.0:
        qassert.require(a >= 1.0, "the density of a gamma distribution with this shape is infinite at zero")
        return 1.0 if a == 1.0 else 0.0
    prefix = _regularised_prefix(a, x)
    return math.exp(a * math.log(x) - x - lgamma(a) - math.log(x)) if prefix == 0.0 else prefix / x


def gamma_p_inv(a: float, p: float) -> float:
    """The x for which ``gamma_p(a, x)`` is p."""
    return _inverse(a, p, 1.0 - p, False)


def gamma_q_inv(a: float, q: float) -> float:
    """The x for which ``gamma_q(a, x)`` is q."""
    return _inverse(a, 1.0 - q, q, True)


def beta(x: float, y: float) -> float:
    """``boost::math::beta``."""
    a = max(x, y)
    b = min(x, y)
    c = a + b
    agh = a + _G - 0.5
    bgh = b + _G - 0.5
    cgh = c + _G - 0.5
    result = _lanczos(_LANCZOS_SCALED, a) * (_lanczos(_LANCZOS_SCALED, b) / _lanczos(_LANCZOS_SCALED, c))
    ambh = a - 0.5 - b
    if abs(b * ambh) < cgh * 100.0 and a > 100.0:
        result *= math.exp(ambh * math.log1p(-b / cgh))
    else:
        result *= math.pow(agh / cgh, ambh)
    return result * math.pow(agh * bgh / (cgh * cgh), b) * math.sqrt(math.e / bgh)


def tgamma(z: float) -> float:
    """``boost::math::tgamma`` for positive arguments."""
    if z < _ROOT_EPSILON:
        return 1.0 / z - _EULER
    if z == math.floor(z) and z <= 23.0:
        return float(math.factorial(int(z) - 1))
    zgh = z + _G - 0.5
    total = _lanczos(_LANCZOS, z)
    if z * math.log(zgh) > _LOG_MAX:
        half = math.pow(zgh, z / 2.0 - 0.25)
        return total * (half / math.exp(zgh)) * half
    return total * (math.pow(zgh, z - 0.5) / math.exp(zgh))


def _incomplete(a: float, x: float, upper: bool) -> float:
    qassert.require(a > 0.0, "shape of the incomplete gamma function must be positive")
    qassert.require(x >= 0.0, "argument of the incomplete gamma function must not be negative")
    if x == 0.0:
        return 1.0 if upper else 0.0
    if x == math.inf:
        return 0.0 if upper else 1.0

    if a < 30.0 and a <= x + 1.0 and x < _LOG_MAX:
        whole = math.floor(a)
        if whole == a and x > 0.6:
            return _complement_if(not upper, _finite_q(a, x))
        if abs(whole - a) == 0.5 and x > 0.2:
            return _complement_if(not upper, _finite_half_q(a, x))
    if x < _ROOT_EPSILON and a > 1.0:
        # above 170 the gamma function overflows and the power is zero
        value = 0.0 if a > 170.0 else math.pow(x, a) / tgamma(a + 1.0) * (1.0 - a * x / (a + 1.0))
        return _complement_if(upper, value)
    if x > 1000.0 and (a < x or abs(a - 50.0) / x < 1.0):
        return _complement_if(not upper, _regularised_prefix(a, x) / x * _large_argument_series(a, x))
    if x < 1.1:
        lower = -0.4 / math.log(x) < a if x < 0.5 else x * 0.75 < a
        return _lower_series(a, x, upper) if lower else _small_upper_part(a, x, not upper)
    if a > 20.0:
        sigma = abs((x - a) / a)
        if 20.0 / a > sigma * sigma if a > 200.0 else sigma < 0.4:
            return _complement_if((x >= a) != upper, _temme(a, x))
    if x - 1.0 / (3.0 * x) < a:
        return _lower_series(a, x, upper)
    prefix = _regularised_prefix(a, x)
    return _complement_if(not upper, 0.0 if prefix == 0.0 else prefix * _upper_fraction(a, x))


def _complement_if(complement: bool, value: float) -> float:
    v = min(value, 1.0)
    return 1.0 - v if complement else v


def _regularised_prefix(a: float, x: float) -> float:
    """``x^a exp(-x) / gamma(a)``."""
    if a < 1.0:
        return math.pow(x, a) * math.exp(-x) / tgamma(a)
    agh = a + _G - 0.5
    d = (x - a - _G + 0.5) / agh
    if abs(d * d * a) <= 100.0 and a > 150.0:
        prefix = math.exp(a * _log1pmx(d) + x * (0.5 - _G) / agh)
    else:
        alx = a * math.log(x / agh)
        amx = a - x
        low = min(alx, amx)
        high = max(alx, amx)
        if low > _LOG_MIN and high < _LOG_MAX:
            prefix = math.pow(x / agh, a) * math.exp(amx)
        elif low / 2.0 > _LOG_MIN and high / 2.0 < _LOG_MAX:
            root = math.pow(x / agh, a / 2.0) * math.exp(amx / 2.0)
            prefix = root * root
        elif low / 4.0 > _LOG_MIN and high / 4.0 < _LOG_MAX and x > a:
            root = math.pow(x / agh, a / 4.0) * math.exp(amx / 4.0)
            prefix = root * root
            prefix *= prefix
        elif _LOG_MIN < amx / a < _LOG_MAX:
            prefix = math.pow(x * math.exp(amx / a) / agh, a)
        else:
            prefix = math.exp(alx + amx)
    return prefix * math.sqrt(agh / math.e) / _lanczos(_LANCZOS_SCALED, a)


def _lower_series(a: float, x: float, upper: bool) -> float:
    prefix = _regularised_prefix(a, x)
    if upper and prefix < 1.0e-290:
        return 1.0
    # for the upper function the one that it is subtracted from is part of the sum
    total = -a / prefix if upper else 0.0
    term = 1.0
    for i in range(1, _MAX_TERMS):
        total += term
        if abs(term) <= abs(_EPSILON * total):
            break
        term *= x / (a + i)
    result = prefix * total / a
    return -result if upper else min(result, 1.0)


def _small_upper_part(a: float, x: float, lower: bool) -> float:
    """For small a and x, where the upper function needs its own series."""
    gamma1pm1 = _tgamma1pm1(a)
    gamma = (gamma1pm1 + 1.0) / a
    powm1 = _powm1(x, a)
    start = (gamma1pm1 - powm1) / a
    p = powm1 + 1.0
    total = ((gamma if lower else 0.0) - start) / p
    power = -x
    for n in range(1, _MAX_TERMS):
        term = power / (a + n)
        total += term
        if abs(term) <= abs(_EPSILON * total):
            break
        power *= -x / (n + 1)
    return (p * total if lower else -p * total) / gamma


def _finite_q(a: float, x: float) -> float:
    """Upper function of an integer shape."""
    term = math.exp(-x)
    total = term
    for n in range(1, int(a)):
        term = term / n * x
        total += term
    return total


def _finite_half_q(a: float, x: float) -> float:
    """Upper function of an integer and a half."""
    e = erfc(math.sqrt(x))
    if e == 0.0 or a < 1.0:
        return e
    term = math.exp(-x) / math.sqrt(math.pi * x) * x / 0.5
    total = term
    for n in range(2, math.ceil(a)):
        term = term / (n - 0.5) * x
        total += term
    return e + total


def _large_argument_series(a: float, x: float) -> float:
    total = 0.0
    term = 1.0
    factor = a - 1.0
    for _ in range(_MAX_TERMS):
        total += term
        if abs(term) <= abs(_EPSILON * total):
            break
        term *= factor / x
        factor -= 1.0
    return total


def _upper_fraction(a: float, x: float) -> float:
    """Continued fraction by Lentz's method."""
    tiny = 16.0 * _MIN_NORMAL
    b = x - a + 3.0
    f = tiny if b == 0.0 else b
    c = f
    d = 0.0
    for k in range(2, _MAX_TERMS):
        ak = k * (a - k)
        b += 2.0
        d = b + ak * d
        if d == 0.0:
            d = tiny
        c = b + ak / c
        if c == 0.0:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) <= _EPSILON:
            break
    return 1.0 / (x - a + 1.0 + (a - 1.0) / f)


def _temme(a: float, x: float) -> float:
    phi = -_log1pmx((x - a) / a)
    y = a * phi
    z = -math.sqrt(2.0 * phi) if x < a else math.sqrt(2.0 * phi)
    powers = [_polynomial(c, z) for c in _TEMME]
    correction = _polynomial(powers, 1.0 / a) * math.exp(-y) / math.sqrt(2.0 * math.pi * a)
    return (-correction if x < a else correction) + erfc(math.sqrt(y)) / 2.0


def _lgamma_small(z: float, zm1: float, zm2: float) -> float:
    result = 0.0
    if zm1 == 0.0 or zm2 == 0.0:
        return 0.0
    if z > 2.0:
        if z >= 3.0:
            while z >= 3.0:
                z -= 1.0
                result += math.log(z)
            zm2 = z - 2.0
        return result + _small(0, zm2 * (z + 1.0), zm2)
    if z < 1.0:
        result = -math.log(z)
        zm2 = zm1
        zm1 = z
        z += 1.0
    return result + (_small(1, zm1 * zm2, zm1) if z <= 1.5 else _small(2, zm2 * zm1, -zm2))


def _small(i: int, factor: float, x: float) -> float:
    return factor * _SMALL_Y[i] + factor * (_polynomial(_SMALL_P[i], x) / _polynomial(_SMALL_Q[i], x))


def _tgamma1pm1(z: float) -> float:
    """``gamma(1 + z) - 1`` for positive z."""
    return math.expm1(_lgamma_small(z + 1.0, z, z - 1.0)) if z < 2.0 else tgamma(1.0 + z) - 1.0


def _powm1(x: float, y: float) -> float:
    """``x^y - 1``."""
    if abs(y * (x - 1.0)) < 0.5 or abs(y) < 0.2:
        log_power = y * math.log(x)
        if log_power < 0.5:
            return math.expm1(log_power)
    return math.pow(x, y) - 1.0


def _log1pmx(x: float) -> float:
    """``log(1 + x) - x``."""
    if abs(x) > 0.95:
        return math.log(1.0 + x) - x
    if abs(x) < _EPSILON:
        return -x * x / 2.0
    total = 0.0
    power = x
    for k in range(2, _MAX_TERMS):
        power *= -x
        term = power / k
        total += term
        if abs(term) <= abs(_EPSILON * total):
            break
    return total


def _inverse(a: float, p: float, q: float, upper: bool) -> float:
    """Halley's method within a bracket.

    Boost begins closer to the solution; from there on the steps are the same, and the last one leaves only rounding.
    """
    qassert.require(a > 0.0, "shape of the incomplete gamma function must be positive")
    qassert.require(0.0 <= p <= 1.0, "probability must be between zero and one")
    qassert.require(q > 0.0, "the quantile of this probability is infinite")
    if p == 0.0:
        return 0.0

    # solve for the probability that was given, or for its complement if that is the smaller one
    given = q if upper else p
    use_upper = (given > 0.9) != upper
    target = 1.0 - given if given > 0.9 else given

    low = 0.0
    high = sys.float_info.max
    x = max(_first_guess(a, p, q), _MIN_NORMAL)
    for _ in range(400):
        f = (_incomplete(a, x, use_upper) - target) * (-1.0 if use_upper else 1.0)
        if f == 0.0:
            return x
        if f > 0.0:
            high = x
        else:
            low = x
        f1 = gamma_p_derivative(a, x)
        divisor = 2.0 * f1 - f * ((a - x - 1.0) / x)
        step = 2.0 * f / divisor if divisor != 0.0 else math.copysign(math.inf, f)
        if abs(step) <= math.ldexp(x, -20):
            # converges with the third power, so what remains is rounding
            return x - step
        guess = x - step
        if not low < guess < high or step * f < 0.0:
            guess = 2.0 * x if high == sys.float_info.max else x / 2.0 if low == 0.0 else 0.5 * (low + high)
        x = guess
        if high - low <= math.ulp(low):
            return x
    qassert.fail("no convergence in the inverse of the incomplete gamma function")


def _first_guess(a: float, p: float, q: float) -> float:
    # the first term of the series, exact for small x
    small = math.exp(min((math.log(p) + lgamma(a + 1.0)) / a, _LOG_MAX))
    if small < 0.1 * (a + 1.0):
        return small / max(1.0 - small / (a + 1.0), 0.5)
    # Wilson and Hilferty
    s = math.sqrt(2.0) * erfc_inv(2.0 * q) if q < 0.5 else -math.sqrt(2.0) * erfc_inv(2.0 * p)
    root = 1.0 - 1.0 / (9.0 * a) + s / (3.0 * math.sqrt(a))
    return a * root * root * root if root > 0.0 else small


def _lanczos(numerator: Sequence[float], z: float) -> float:
    if z <= 1.0:
        return _polynomial(numerator, z) / _polynomial(_LANCZOS_DENOMINATOR, z)
    r = 1.0 / z
    n = numerator[0]
    d = _LANCZOS_DENOMINATOR[0]
    for i in range(1, len(numerator)):
        n = n * r + numerator[i]
        d = d * r + _LANCZOS_DENOMINATOR[i]
    return n / d


def _polynomial(c: Sequence[float], x: float) -> float:
    total = c[-1]
    for i in range(len(c) - 2, -1, -1):
        total = total * x + c[i]
    return total


__all__ = [
    "beta",
    "gamma_p",
    "gamma_p_derivative",
    "gamma_p_inv",
    "gamma_q",
    "gamma_q_inv",
    "lgamma",
    "tgamma",
]
