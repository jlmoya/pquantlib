"""DiscountSpreadedTermStructure — alias for ``InterpolatedSpreadDiscountCurve``.

# C++ parity: ql/termstructures/yield/spreaddiscountcurve.hpp (v1.44.1).
#             ``SpreadDiscountCurve`` is C++'s name;
#             ``DiscountSpreadedTermStructure`` is one of this port only.
"""

from __future__ import annotations

from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import (
    InterpolatedSpreadDiscountCurve,
)

DiscountSpreadedTermStructure = InterpolatedSpreadDiscountCurve
SpreadDiscountCurve = InterpolatedSpreadDiscountCurve
