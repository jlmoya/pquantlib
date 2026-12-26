"""ConstNotionalCrossCurrencySwap — generic constant-notional cross-currency swap.

# C++ parity: ql/instruments/constnotionalcrosscurrencyswap.hpp (v1.44.1).

The notionals are constant and exchanged at inception and at maturity. The first leg holds the pay-currency cash flows
and the second the receive-currency cash flows. Everything it does is in
:class:`~pquantlib.instruments.cross_currency_swap.CrossCurrencySwap`.
"""

from __future__ import annotations

from pquantlib.instruments.cross_currency_swap import (
    CrossCurrencySwap,
    CrossCurrencySwapArguments,
    CrossCurrencySwapResults,
)
from pquantlib.pricingengines.generic_engine import GenericEngine


class ConstNotionalCrossCurrencySwapArguments(CrossCurrencySwapArguments):
    """# C++ parity: ``ConstNotionalCrossCurrencySwap::arguments``."""


class ConstNotionalCrossCurrencySwapResults(CrossCurrencySwapResults):
    """# C++ parity: ``ConstNotionalCrossCurrencySwap::results``."""


class ConstNotionalCrossCurrencySwapEngine(
    GenericEngine[ConstNotionalCrossCurrencySwapArguments, ConstNotionalCrossCurrencySwapResults]
):
    """Base engine for constant-notional cross-currency swaps.

    # C++ parity: ``ConstNotionalCrossCurrencySwap::engine``.
    """

    def __init__(self) -> None:
        super().__init__(ConstNotionalCrossCurrencySwapArguments(), ConstNotionalCrossCurrencySwapResults())


class ConstNotionalCrossCurrencySwap(CrossCurrencySwap):
    """Generic constant-notional cross-currency swap."""


__all__ = [
    "ConstNotionalCrossCurrencySwap",
    "ConstNotionalCrossCurrencySwapArguments",
    "ConstNotionalCrossCurrencySwapEngine",
    "ConstNotionalCrossCurrencySwapResults",
]
