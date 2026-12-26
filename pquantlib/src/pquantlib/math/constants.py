"""Math constants.

# C++ parity: ql/mathconstants.hpp + ql/types.hpp QL_EPSILON, QL_MAX_REAL (v1.42.1).

The C++ source ``ql/mathconstants.hpp`` defines M_PI, M_E, M_SQRT2, etc. as
preprocessor macros (or pulls them from <cmath>). The Python port surfaces
them as module-level ``Final[float]`` constants, written as the C++ literals:
computed at run time, ``1/sqrt(2)``, ``1/log(10)`` and ``sqrt(pi)`` each come
out one unit in the last place away from them.

QL_EPSILON in C++ is ``std::numeric_limits<double>::epsilon()`` ≈ 2.22e-16.
QL_MAX_REAL is ``std::numeric_limits<double>::max()`` ≈ 1.7977e308.
"""

from __future__ import annotations

import sys
from typing import Final

# Mathematical constants, in the order of ql/mathconstants.hpp.
M_E: Final[float] = 2.71828182845904523536
M_LOG2E: Final[float] = 1.44269504088896340736
M_LOG10E: Final[float] = 0.434294481903251827651
M_IVLN10: Final[float] = 0.434294481903251827651
M_LN2: Final[float] = 0.693147180559945309417
M_LOG2_E: Final[float] = 0.693147180559945309417
M_LN10: Final[float] = 2.30258509299404568402
M_PI: Final[float] = 3.141592653589793238462643383280
M_TWOPI: Final[float] = M_PI * 2.0
M_PI_2: Final[float] = 1.57079632679489661923
M_PI_4: Final[float] = 0.785398163397448309616
M_3PI_4: Final[float] = 2.3561944901923448370
M_SQRTPI: Final[float] = 1.77245385090551602792981
M_1_PI: Final[float] = 0.318309886183790671538
M_2_PI: Final[float] = 0.636619772367581343076
M_1_SQRTPI: Final[float] = 0.564189583547756286948
M_2_SQRTPI: Final[float] = 1.12837916709551257390
M_SQRT2: Final[float] = 1.41421356237309504880
M_SQRT_2: Final[float] = 0.7071067811865475244008443621048490392848359376887
M_SQRT1_2: Final[float] = 0.7071067811865475244008443621048490392848359376887
M_LN2LO: Final[float] = 1.9082149292705877000e-10
M_LN2HI: Final[float] = 6.9314718036912381649e-1
M_SQRT3: Final[float] = 1.73205080756887719000
M_INVLN2: Final[float] = 1.4426950408889633870

# QL-specific machine-precision constants.
QL_EPSILON: Final[float] = sys.float_info.epsilon
QL_MAX_REAL: Final[float] = sys.float_info.max
QL_MIN_REAL: Final[float] = -QL_MAX_REAL
QL_MIN_POSITIVE_REAL: Final[float] = sys.float_info.min
QL_MAX_INTEGER: Final[int] = 2**31 - 1
QL_MIN_INTEGER: Final[int] = -(2**31)
