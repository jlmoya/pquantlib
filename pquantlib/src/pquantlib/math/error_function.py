"""Error function (erf).

# C++ parity: ql/math/errorfunction.{hpp,cpp} (v1.43), the algorithm of Sun Microsystems.

``math.erf`` is not a replacement: it may round the last digit the other way, and
``1 + erf(x)``, the tail of the normal distribution, magnifies that a million times
and more.
"""

from __future__ import annotations

import math
from typing import Final

from pquantlib.math import ieee

_ERX: Final[float] = 8.45062911510467529297e-01
_EFX: Final[float] = 1.28379167095512586316e-01
_EFX8: Final[float] = 1.02703333676410069053e+00
_TINY: Final[float] = 2.220446049250313e-16  # C++ uses QL_EPSILON here
_DBL_MIN: Final[float] = 2.2250738585072014e-308

# Coefficients, named as in C++.
_PP0: Final[float] = 1.28379167095512558561e-01
_PP1: Final[float] = -3.25042107247001499370e-01
_PP2: Final[float] = -2.84817495755985104766e-02
_PP3: Final[float] = -5.77027029648944159157e-03
_PP4: Final[float] = -2.37630166566501626084e-05
_QQ1: Final[float] = 3.97917223959155352819e-01
_QQ2: Final[float] = 6.50222499887672944485e-02
_QQ3: Final[float] = 5.08130628187576562776e-03
_QQ4: Final[float] = 1.32494738004321644526e-04
_QQ5: Final[float] = -3.96022827877536812320e-06
_PA0: Final[float] = -2.36211856075265944077e-03
_PA1: Final[float] = 4.14856118683748331666e-01
_PA2: Final[float] = -3.72207876035701323847e-01
_PA3: Final[float] = 3.18346619901161753674e-01
_PA4: Final[float] = -1.10894694282396677476e-01
_PA5: Final[float] = 3.54783043256182359371e-02
_PA6: Final[float] = -2.16637559486879084300e-03
_QA1: Final[float] = 1.06420880400844228286e-01
_QA2: Final[float] = 5.40397917702171048937e-01
_QA3: Final[float] = 7.18286544141962662868e-02
_QA4: Final[float] = 1.26171219808761642112e-01
_QA5: Final[float] = 1.36370839120290507362e-02
_QA6: Final[float] = 1.19844998467991074170e-02
_RA0: Final[float] = -9.86494403484714822705e-03
_RA1: Final[float] = -6.93858572707181764372e-01
_RA2: Final[float] = -1.05586262253232909814e+01
_RA3: Final[float] = -6.23753324503260060396e+01
_RA4: Final[float] = -1.62396669462573470355e+02
_RA5: Final[float] = -1.84605092906711035994e+02
_RA6: Final[float] = -8.12874355063065934246e+01
_RA7: Final[float] = -9.81432934416914548592e+00
_SA1: Final[float] = 1.96512716674392571292e+01
_SA2: Final[float] = 1.37657754143519042600e+02
_SA3: Final[float] = 4.34565877475229228821e+02
_SA4: Final[float] = 6.45387271733267880336e+02
_SA5: Final[float] = 4.29008140027567833386e+02
_SA6: Final[float] = 1.08635005541779435134e+02
_SA7: Final[float] = 6.57024977031928170135e+00
_SA8: Final[float] = -6.04244152148580987438e-02
_RB0: Final[float] = -9.86494292470009928597e-03
_RB1: Final[float] = -7.99283237680523006574e-01
_RB2: Final[float] = -1.77579549177547519889e+01
_RB3: Final[float] = -1.60636384855821916062e+02
_RB4: Final[float] = -6.37566443368389627722e+02
_RB5: Final[float] = -1.02509513161107724954e+03
_RB6: Final[float] = -4.83519191608651397019e+02
_SB1: Final[float] = 3.03380607434824582924e+01
_SB2: Final[float] = 3.25792512996573918826e+02
_SB3: Final[float] = 1.53672958608443695994e+03
_SB4: Final[float] = 3.19985821950859553908e+03
_SB5: Final[float] = 2.55305040643316442583e+03
_SB6: Final[float] = 4.74528541206955367215e+02
_SB7: Final[float] = -2.24409524465858183362e+01


class ErrorFunction:
    """Function object: ``ErrorFunction()(x)`` returns erf(x)."""

    def __call__(self, x: float) -> float:
        if not math.isfinite(x):
            return x if math.isnan(x) else math.copysign(1.0, x)
        ax = abs(x)
        if ax < 0.84375:
            if ax < 3.7252902984e-09:  # abs(x) < 2**-28
                if ax < _DBL_MIN * 16:
                    return 0.125 * (8.0 * x + _EFX8 * x)
                return x + _EFX * x
            z = x * x
            r = _PP0 + z * (_PP1 + z * (_PP2 + z * (_PP3 + z * _PP4)))
            s = 1.0 + z * (_QQ1 + z * (_QQ2 + z * (_QQ3 + z * (_QQ4 + z * _QQ5))))
            return x + x * (r / s)
        if ax < 1.25:
            s = ax - 1.0
            p = _PA0 + s * (_PA1 + s * (_PA2 + s * (_PA3 + s * (_PA4 + s * (_PA5 + s * _PA6)))))
            q = 1.0 + s * (_QA1 + s * (_QA2 + s * (_QA3 + s * (_QA4 + s * (_QA5 + s * _QA6)))))
            y = p / q
            return _ERX + y if x >= 0 else -_ERX - y
        if ax >= 6:
            return 1.0 - _TINY if x >= 0 else _TINY - 1.0
        s = 1.0 / (ax * ax)
        if ax < 2.85714285714285:
            p = _RA0 + s * (_RA1 + s * (_RA2 + s * (_RA3 + s * (_RA4 + s * (_RA5 + s * (_RA6 + s * _RA7))))))
            q = 1.0 + s * (
                _SA1 + s * (_SA2 + s * (_SA3 + s * (_SA4 + s * (_SA5 + s * (_SA6 + s * (_SA7 + s * _SA8))))))
            )
        else:
            p = _RB0 + s * (_RB1 + s * (_RB2 + s * (_RB3 + s * (_RB4 + s * (_RB5 + s * _RB6)))))
            q = 1.0 + s * (_SB1 + s * (_SB2 + s * (_SB3 + s * (_SB4 + s * (_SB5 + s * (_SB6 + s * _SB7))))))
        r = ieee.exp(-ax * ax - 0.5625 + p / q)
        return 1.0 - r / ax if x >= 0 else r / ax - 1.0
