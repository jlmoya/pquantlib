"""What the CLV model cases of this area share."""

from __future__ import annotations

from collections.abc import Callable

from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure


def bs_process(
    spot: Quote, dividend_ts: YieldTermStructure, risk_free_ts: YieldTermStructure, vol_ts: BlackVolTermStructure
) -> GeneralizedBlackScholesProcess:
    """The process with its arguments in the order of C++'s constructor."""
    return GeneralizedBlackScholesProcess(
        x0=spot, dividend_ts=dividend_ts, risk_free_ts=risk_free_ts, black_vol_ts=vol_ts
    )


class CLVModelPayoff(PlainVanillaPayoff):
    """``CLVModelPayoff``: the payoff for the underlying that ``g`` gives for a value of the kernel."""

    def __init__(self, option_type: OptionType, strike: float, g: Callable[[float], float]) -> None:
        super().__init__(option_type, strike)
        self._g = g

    def __call__(self, price: float) -> float:
        return super().__call__(self._g(price))
