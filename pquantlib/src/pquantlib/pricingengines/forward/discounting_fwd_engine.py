"""A second name for the class of :mod:`discounting_fx_forward_engine`.

# C++ parity: ql/pricingengines/forward/discountingfxforwardengine.{hpp,cpp}
#             (v1.43) — the C++ class is ``DiscountingFxForwardEngine``.
"""

from __future__ import annotations

from pquantlib.pricingengines.forward.discounting_fx_forward_engine import (
    DiscountingFxForwardEngine,
)

#: The same class as :class:`DiscountingFxForwardEngine`.
DiscountingFwdEngine = DiscountingFxForwardEngine

__all__ = ["DiscountingFwdEngine", "DiscountingFxForwardEngine"]
