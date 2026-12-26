"""ZeroCurve — the name of C++ for ``InterpolatedZeroCurve`` (with Linear).

# C++ parity: ql/termstructures/yield/zerocurve.hpp (v1.44.1)
#   typedef InterpolatedZeroCurve<Linear> ZeroCurve;

The default interpolator of ``InterpolatedZeroCurve`` is ``LinearInterpolation``. The name is assigned and not
declared with ``type``, so that a curve can be made with it.
"""

from __future__ import annotations

from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve

ZeroCurve = InterpolatedZeroCurve
