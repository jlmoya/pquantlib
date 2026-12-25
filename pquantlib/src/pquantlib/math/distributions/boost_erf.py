# (C) Copyright John Maddock 2006.
# (C) Copyright Matt Borland 2024.
#
# Python port of erf_imp and erf_inv_imp in Boost.Math (boost/math/special_functions/erf.hpp and detail/erf_inv.hpp).
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's complementary error function and its inverse, in double precision.

C++ QuantLib takes the normal distribution from Boost in some places. Other formulas for the same function, those of
``math.erfc`` and SciPy among them, differ in the last bits.
"""

from __future__ import annotations

import math
from typing import Final, NamedTuple

from pquantlib import qassert


class _Rational(NamedTuple):
    """``y + p(x) / q(x)``, with coefficients from the lowest power up."""

    y: float
    p: tuple[float, ...]
    q: tuple[float, ...]

    def ratio(self, x: float) -> float:
        return _polynomial(self.p, x) / _polynomial(self.q, x)


# For z below 0.5, 1.5, 2.5, 4.5 and 28.
_ERF: Final = (
    _Rational(
        1.0449485778808594,
        (
            0.08343058921465318,
            -0.3381651344593609,
            -0.050999073514677744,
            -0.007727583458021333,
            -0.0003227801209646057,
        ),
        (
            1.0,
            0.455004033050794,
            0.08752226001422525,
            0.008585719250744061,
            0.000370900071787748,
        ),
    ),
    _Rational(
        0.40593576431274414,
        (
            -0.09809059221628125,
            0.17811466584112035,
            0.19100369579677542,
            0.08889003689678844,
            0.01950490012512188,
            0.0018042453829701423,
        ),
        (
            1.0,
            1.8475907098300222,
            1.4262800484551132,
            0.5780528048899024,
            0.12385097467900864,
            0.011338523357700142,
            3.3751147248309467e-06,
        ),
    ),
    _Rational(
        0.5067281723022461,
        (
            -0.024350047620769845,
            0.03865403750357072,
            0.04394818964209516,
            0.017567943631180208,
            0.0032396240629084215,
            0.00023583911559688073,
        ),
        (
            1.0,
            1.5399149494855244,
            0.9824037091579202,
            0.3257329247824444,
            0.05639218374204782,
            0.004103697239789046,
        ),
    ),
    _Rational(
        0.5405750274658203,
        (
            0.0029527671653097167,
            0.013738442589635533,
            0.008408076155555853,
            0.0021282562091461863,
            0.00025026996154479465,
            1.1321240664884757e-05,
        ),
        (
            1.0,
            1.0421781416693843,
            0.4425976594815631,
            0.09584927263010615,
            0.010598290648487654,
            0.00047941126952171447,
        ),
    ),
    _Rational(
        0.5579090118408203,
        (
            0.006280571706269649,
            0.01753898340524933,
            -0.21265225287280423,
            -0.68771768115365,
            -2.5518551727311523,
            -3.2272945176414374,
            -2.817540111451338,
        ),
        (
            1.0,
            2.792577509805753,
            11.056723792780016,
            15.930646027911795,
            22.93673765228806,
            13.506417019180288,
            5.484091822386417,
        ),
    ),
)

# For p up to 0.5, q from 0.25, and then x = sqrt(-log(q)) below 3, 6, 18, 44 and above.
_INVERSE: Final = (
    _Rational(
        0.08913147449493408,
        (
            -0.0005087819496582806,
            -0.008368748197417368,
            0.03348066254097446,
            -0.012692614766297404,
            -0.03656379714117627,
            0.02198786811111689,
            0.008226878746769157,
            -0.005387729650712429,
        ),
        (
            1.0,
            -0.9700050433032906,
            -1.5657455823417585,
            1.5622155839842302,
            0.662328840472003,
            -0.7122890234154284,
            -0.05273963823400997,
            0.07952836873415717,
            -0.0023339375937419,
            0.0008862163904564247,
        ),
    ),
    _Rational(
        2.249481201171875,
        (
            -0.20243350835593876,
            0.10526468069939171,
            8.3705032834312,
            17.644729840837403,
            -18.851064805871424,
            -44.6382324441787,
            17.445385985570866,
            21.12946554483405,
            -3.6719225470772936,
        ),
        (
            1.0,
            6.242641248542475,
            3.971343795334387,
            -28.66081804998,
            -20.14326346804852,
            48.560921310873994,
            10.826866735546016,
            -22.643693341313973,
            1.7211476576120028,
        ),
    ),
    _Rational(
        0.807220458984375,
        (
            -0.1311027816799519,
            -0.16379404719331705,
            0.11703015634199525,
            0.38707973897260434,
            0.3377855389120359,
            0.14286953440815717,
            0.029015791000532906,
            0.0021455899538880526,
            -6.794655751811263e-07,
            2.8522533178221704e-08,
            -6.81149956853777e-10,
        ),
        (
            1.0,
            3.4662540724256723,
            5.381683457070069,
            4.778465929458438,
            2.5930192162362027,
            0.848854343457902,
            0.15226433829533179,
            0.011059242293464892,
        ),
    ),
    _Rational(
        0.9399557113647461,
        (
            -0.0350353787183178,
            -0.0022242652921344794,
            0.018557330651423107,
            0.009508047013259196,
            0.0018712349281955923,
            0.00015754461742496055,
            4.60469890584318e-06,
            -2.304047769118826e-10,
            2.6633922742578204e-12,
        ),
        (
            1.0,
            1.3653349817554064,
            0.7620591645536234,
            0.22009110576413124,
            0.03415891436709477,
            0.00263861676657016,
            7.646752923027944e-05,
        ),
    ),
    _Rational(
        0.9836282730102539,
        (
            -0.016743100507663373,
            -0.0011295143874558028,
            0.001056288621524929,
            0.00020938631748758808,
            1.4962478375834237e-05,
            4.4969678992770644e-07,
            4.625961635228786e-09,
            -2.811287356288318e-14,
            9.905570997331033e-17,
        ),
        (
            1.0,
            0.5914293448864175,
            0.1381518657490833,
            0.016074608709367652,
            0.0009640118070051656,
            2.7533547476472603e-05,
            2.82243172016108e-07,
        ),
    ),
    _Rational(
        0.9971456527709961,
        (
            -0.002497821279189813,
            -7.79190719229054e-06,
            2.5472303741302746e-05,
            1.6239777734251093e-06,
            3.963410113048012e-08,
            4.116328311909442e-10,
            1.4559628671867504e-12,
            -1.1676501239718427e-18,
        ),
        (
            1.0,
            0.2071231122144225,
            0.01694108381209759,
            0.0006905382656226846,
            1.4500735981823264e-05,
            1.4443775662814415e-07,
            5.097612765997785e-10,
        ),
    ),
    _Rational(
        0.9994134902954102,
        (
            -0.0005390429110190785,
            -2.8398759004727723e-07,
            8.994651148922914e-07,
            2.2934585926592085e-08,
            2.2556144486350015e-10,
            9.478466275030226e-13,
            1.3588013010892486e-15,
            -3.4889039339994887e-22,
        ),
        (
            1.0,
            0.08457462340018994,
            0.002820929847262647,
            4.682929219408942e-05,
            3.999688121938621e-07,
            1.6180929088790448e-09,
            2.315586083102596e-12,
        ),
    ),
)


_ERF_SHIFT: Final = (0.0, 0.5, 1.5, 3.5)
_INVERSE_SHIFT: Final = (0.0, 0.25, 1.125, 3.0, 6.0, 18.0, 44.0)


def erfc(x: float) -> float:
    """``boost::math::erfc``."""
    qassert.require(not math.isnan(x), "argument of erfc is not a number")
    if x < -0.5:
        return 2.0 - _erfc_tail(-x)
    if x < 0.5:
        return 1.0 + _erf_small(-x) if x < 0.0 else 1.0 - _erf_small(x)
    return _erfc_tail(x)


def erfc_inv(z: float) -> float:
    """``boost::math::erfc_inv``."""
    qassert.require(0.0 < z < 2.0, "argument of the inverse erfc must be between 0 and 2")
    if z > 1.0:
        q = 2.0 - z
        return -_erf_inv(1.0 - q, q)
    return _erf_inv(1.0 - z, z)


def _erf_small(z: float) -> float:
    if z == 0.0:
        return 0.0
    if z < 1.0e-10:
        return z * 1.125 + z * 0.003379167095512573896158903121545171688
    return z * (_ERF[0].y + _ERF[0].ratio(z * z))


def _erfc_tail(z: float) -> float:
    if z >= 28.0:
        return 0.0
    if z < 1.5:
        return (_ERF[1].y + _ERF[1].ratio(z - _ERF_SHIFT[1])) * (math.exp(-z * z) / z)
    i = 2 if z < 2.5 else 3 if z < 4.5 else 4
    r = _ERF[i].y + _ERF[i].ratio(1.0 / z if i == 4 else z - _ERF_SHIFT[i])
    # z squared in two parts, so that the exponential keeps its accuracy
    mantissa, exponent = math.frexp(z)
    hi = math.ldexp(math.floor(math.ldexp(mantissa, 26)), exponent - 26)
    lo = z - hi
    square = z * z
    error = ((hi * hi - square) + 2.0 * hi * lo) + lo * lo
    return r * (math.exp(-square) * math.exp(-error) / z)


def _erf_inv(p: float, q: float) -> float:
    if p <= 0.5:
        g = p * (p + 10.0)
        return g * _INVERSE[0].y + g * _INVERSE[0].ratio(p)
    if q >= 0.25:
        return math.sqrt(-2.0 * math.log(q)) / (_INVERSE[1].y + _INVERSE[1].ratio(q - _INVERSE_SHIFT[1]))
    x = math.sqrt(-math.log(q))
    i = 2 if x < 3.0 else 3 if x < 6.0 else 4 if x < 18.0 else 5 if x < 44.0 else 6
    return _INVERSE[i].y * x + _INVERSE[i].ratio(x - _INVERSE_SHIFT[i]) * x


def _polynomial(a: tuple[float, ...], x: float) -> float:
    """Even and odd powers apart, in Boost's order of operations."""
    x2 = x * x
    top = len(a) - 1
    first = a[top]
    second = a[top - 1]
    for i in range(top - 2, -1, -2):
        first = first * x2 + a[i]
    for i in range(top - 3, -1, -2):
        second = second * x2 + a[i]
    return first + second * x if top % 2 == 0 else first * x + second


__all__ = ["erfc", "erfc_inv"]
