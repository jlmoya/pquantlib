"""BlackScholesCalculator — Black-Scholes 1973 calculator (BSM-shifted Black 1976).

# C++ parity: ql/pricingengines/blackscholescalculator.{hpp,cpp}
# (v1.42.1).

Convenience wrapper around :class:`BlackCalculator` that takes
``(payoff, spot, growth, std_dev, discount)`` where
``growth = exp(-q * T)`` is the dividend discount factor. Internally
it computes the forward ``spot * growth / discount`` and routes through
``BlackCalculator``; the sensitivities to the spot are those at
its own spot unless another one is given.
"""

from __future__ import annotations

from typing import overload

from pquantlib import qassert
from pquantlib.math.ieee import divide
from pquantlib.payoffs import OptionType, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator


class BlackScholesCalculator(BlackCalculator):
    """BSM calculator: takes spot + growth instead of a precomputed forward.

    # C++ parity: ``BlackScholesCalculator``.
    """

    def __init__(
        self,
        payoff: StrikedTypePayoff,
        spot: float,
        growth: float,
        std_dev: float,
        discount: float = 1.0,
    ) -> None:
        super().__init__(payoff, divide(spot * growth, discount), std_dev, discount)
        qassert.require(spot > 0.0, f"spot ({spot:g}) must be positive")
        qassert.require(growth > 0.0, f"growth ({growth:g}) must be positive")
        self._spot: float = spot
        self._growth: float = growth

    @classmethod
    def from_type_strike(  # type: ignore[override]
        cls,
        option_type: OptionType,
        strike: float,
        spot: float,
        growth: float,
        std_dev: float,
        discount: float = 1.0,
    ) -> BlackScholesCalculator:
        """For a plain vanilla payoff.

        # C++ parity: the constructor with ``Option::Type`` and ``Real strike``.
        """
        return cls(PlainVanillaPayoff(option_type, strike), spot, growth, std_dev, discount)

    # The sensitivities to the spot take the one of the calculator, or another one.

    def delta(self, spot: float | None = None) -> float:
        return super().delta(self._spot if spot is None else spot)

    def elasticity(self, spot: float | None = None) -> float:
        return super().elasticity(self._spot if spot is None else spot)

    def gamma(self, spot: float | None = None) -> float:
        return super().gamma(self._spot if spot is None else spot)

    @overload
    def theta(self, maturity: float) -> float: ...
    @overload
    def theta(self, spot: float, maturity: float) -> float: ...
    def theta(self, *args: float, **kwargs: float) -> float:
        return super().theta(*self._spot_and_maturity(*args, **kwargs))

    @overload
    def theta_per_day(self, maturity: float) -> float: ...
    @overload
    def theta_per_day(self, spot: float, maturity: float) -> float: ...
    def theta_per_day(self, *args: float, **kwargs: float) -> float:
        return super().theta_per_day(*self._spot_and_maturity(*args, **kwargs))

    def _spot_and_maturity(self, spot: float | None = None, maturity: float | None = None) -> tuple[float, float]:
        """A single number is the maturity."""
        if maturity is None:
            spot, maturity = None, spot
        assert maturity is not None
        return (self._spot if spot is None else spot), maturity


__all__ = ["BlackScholesCalculator"]
