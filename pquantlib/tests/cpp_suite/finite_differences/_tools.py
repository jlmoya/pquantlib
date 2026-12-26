"""What the cases of this area repeat."""

from __future__ import annotations

from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.date import Date
from pquantlib.time.month import Month


def date(day: int, month: Month, year: int) -> Date:
    return Date.from_ymd(day, month, year)


def heston_process(
    risk_free_rate: YieldTermStructure,
    dividend_yield: YieldTermStructure,
    s0: Quote | float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
) -> HestonProcess:
    """The arguments in the order of C++."""
    return HestonProcess(
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        s0=s0 if isinstance(s0, Quote) else SimpleQuote(s0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )


def bs_process(
    s0: Quote | float,
    dividend_ts: YieldTermStructure,
    risk_free_ts: YieldTermStructure,
    vol: BlackVolTermStructure,
) -> BlackScholesMertonProcess:
    """The arguments in the order of C++."""
    return BlackScholesMertonProcess(
        x0=s0 if isinstance(s0, Quote) else SimpleQuote(s0),
        dividend_ts=dividend_ts,
        risk_free_ts=risk_free_ts,
        black_vol_ts=vol,
    )
