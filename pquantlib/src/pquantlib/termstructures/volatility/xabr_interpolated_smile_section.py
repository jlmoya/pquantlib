"""What the smile sections that fit a SABR-like model to quotes share.

# C++ parity: the same code stands in sabrinterpolatedsmilesection.{hpp,cpp},
# noarbsabrinterpolatedsmilesection.{hpp,cpp}, sviinterpolatedsmilesection.{hpp,cpp}
# and zabrinterpolatedsmilesection.hpp (v1.43).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.time.date import Date


def _quote(value: float | Quote | None) -> Quote:
    return value if isinstance(value, Quote) else SimpleQuote(value)


class XabrInterpolatedSmileSection[Fit: XabrInterpolation](SmileSection, LazyObject):
    """Smile section fitted to the volatilities of one expiry.

    It fits when something is first asked of it, and again after a change of a
    quote or of the evaluation date.

    Args:
        option_date: option expiry date.
        forward: the forward, a number or a quote.
        strikes: strikes, or their distance to the forward with ``has_floating_strikes``.
        vols: volatilities, numbers or quotes, or their distance to ``atm_volatility``
            with ``has_floating_strikes``. An invalid quote is left out of the fit.
        atm_volatility: needed with ``has_floating_strikes`` only.
        vega_weighted / end_criteria / method: see :class:`XabrInterpolation`.
        day_counter: from the reference date to ``option_date``.
        reference_date: the evaluation date if None, as always in C++.
        shift: shift of the strikes and the forward.
    """

    def __init__(
        self,
        *,
        option_date: Date,
        forward: float | Quote,
        strikes: Sequence[float],
        vols: Sequence[float | Quote],
        atm_volatility: float | Quote | None = None,
        has_floating_strikes: bool = False,
        vega_weighted: bool = True,
        end_criteria: EndCriteria | None = None,
        method: OptimizationMethod | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        shift: float = 0.0,
    ) -> None:
        LazyObject.__init__(self)
        SmileSection.__init__(
            self,
            exercise_date=option_date,
            day_counter=day_counter if day_counter is not None else Actual365Fixed(),
            reference_date=reference_date,
            shift=shift,
        )
        qassert.require(
            len(strikes) == len(vols),
            f"mismatch between number of strikes ({len(strikes)}) and of volatilities ({len(vols)})",
        )
        qassert.require(
            atm_volatility is not None or not has_floating_strikes,
            "has_floating_strikes requires atm_volatility",
        )
        self._forward: Quote = _quote(forward)
        self._atm_volatility: Quote = _quote(atm_volatility)
        self._strikes: list[float] = [float(k) for k in strikes]
        self._vol_quotes: list[Quote] = [_quote(v) for v in vols]
        self._has_floating_strikes: bool = has_floating_strikes
        self._vega_weighted: bool = vega_weighted
        self._end_criteria: EndCriteria | None = end_criteria
        self._method: OptimizationMethod | None = method
        self._forward_value: float = 0.0
        self._actual_strikes: list[float] = []
        self._interp: Fit | None = None
        for quote in (self._forward, self._atm_volatility, *self._vol_quotes):
            quote.register_with(self)

    @abstractmethod
    def _fit(self, strikes: list[float], vols: list[float], forward: float) -> Fit:
        """Subclass: the model fitted to the slice."""

    # --- LazyObject -----------------------------------------------------

    def _perform_calculations(self) -> None:
        self._forward_value = self._forward.value()
        self._actual_strikes = []
        vols: list[float] = []
        for k, quote in zip(self._strikes, self._vol_quotes, strict=True):
            if quote.is_valid():
                if self._has_floating_strikes:
                    self._actual_strikes.append(self._forward_value + k)
                    vols.append(self._atm_volatility.value() + quote.value())
                else:
                    self._actual_strikes.append(k)
                    vols.append(quote.value())
        self._interp = self._fit(self._actual_strikes, vols, self._forward_value)

    def update(self) -> None:
        LazyObject.update(self)
        SmileSection.update(self)

    def _fitted(self) -> Fit:
        self.calculate()
        assert self._interp is not None
        return self._interp

    # --- inspectors -----------------------------------------------------

    def rms_error(self) -> float:
        return self._fitted().rms_error()

    def max_error(self) -> float:
        return self._fitted().max_error()

    def end_criteria(self) -> Type:
        return self._fitted().end_criteria()

    def converged(self) -> bool:
        return self._fitted().converged()

    # --- SmileSection ---------------------------------------------------

    def min_strike(self) -> float:
        self.calculate()
        return self._actual_strikes[0]

    def max_strike(self) -> float:
        self.calculate()
        return self._actual_strikes[-1]

    def atm_level(self) -> float:
        self.calculate()
        return self._forward_value

    def _volatility_impl(self, strike: float) -> float:
        return self._fitted().value(strike)

    def _variance_impl(self, strike: float) -> float:
        v = self._fitted().value(strike)
        return v * v * self.exercise_time()


__all__ = ["XabrInterpolatedSmileSection"]
