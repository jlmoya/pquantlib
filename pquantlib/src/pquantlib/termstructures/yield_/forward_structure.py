"""ForwardRateStructure — curve that is given by its instantaneous forward rates.

# C++ parity: ql/termstructures/yield/forwardstructure.hpp +
#             ql/termstructures/yield/forwardstructure.cpp (v1.44.1)

Deprecated in C++: the forward rates are integrated numerically with a thousand
steps for each zero yield, which is slow and not exact. A curve that can
calculate its zero yields should derive from ``ZeroYieldStructure``.
"""

from __future__ import annotations

from abc import abstractmethod
from warnings import deprecated

from pquantlib.termstructures.yield_.zero_yield_structure import ZeroYieldStructure


@deprecated("Use ZeroYieldStructure instead")
class ForwardRateStructure(ZeroYieldStructure):
    """Adapter: implement ``_forward_impl``, get zero yields and discounts for free."""

    @abstractmethod
    def _forward_impl(self, t: float) -> float:
        """Instantaneous forward rate at time ``t``."""

    def _zero_yield_impl(self, t: float) -> float:
        # C++ parity: forwardstructure.cpp:45-57.
        if t == 0.0:
            return self._forward_impl(0.0)
        total = 0.5 * self._forward_impl(0.0)
        dt = t / 1000
        i = dt
        while i < t:
            total += self._forward_impl(i)
            i += dt
        total += 0.5 * self._forward_impl(t)
        return total * dt / t


__all__ = ["ForwardRateStructure"]
