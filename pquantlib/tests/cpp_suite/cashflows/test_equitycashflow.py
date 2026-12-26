"""Cash flows on an equity index, in the currency of the index or in another one.

# C++ parity: test-suite/equitycashflow.cpp (v1.44.1).

Volatilities and quotes have no links here. Where C++ links another one, its quote gets the new value; where C++ links
nothing, the pricer is built with ``None``.
"""

from __future__ import annotations

import math

import pytest

from pquantlib.cashflows.equity_cashflow import EquityCashFlow, EquityQuantoCashFlowPricer
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import BlackVolTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date

from ..utilities import flat_rate, flat_vol
from ._tools import APR, JAN, Checks, date, set_evaluation_date

_DAY_COUNTER = Actual365Fixed()
_TOLERANCE = 1.0e-6


class _CommonVars:
    notional = 1.0e7

    def __init__(self) -> None:
        calendar = TARGET()
        today = calendar.adjust(date(27, JAN, 2023))
        set_evaluation_date(today)
        self.local_ccy_interest = RelinkableYieldTermStructure()
        self.dividend = RelinkableYieldTermStructure()
        self.quanto_ccy_interest = RelinkableYieldTermStructure()
        self.spot = SimpleQuote(8700.0)
        self.equity_index = EquityIndex(
            "eqIndex", calendar, EURCurrency(), self.local_ccy_interest, self.dividend, self.spot
        )
        self.equity_index.add_fixing(date(5, JAN, 2023), 9010.0)
        self.equity_index.add_fixing(today, 8690.0)

        self.local_ccy_interest.link_to(flat_rate(0.0375, _DAY_COUNTER))
        self.dividend.link_to(flat_rate(0.005, _DAY_COUNTER))
        self.quanto_ccy_interest.link_to(flat_rate(0.001, _DAY_COUNTER))
        self._equity_vol_quote, self._fx_vol_quote = SimpleQuote(0.4), SimpleQuote(0.2)
        self.equity_vol: BlackVolTermStructure | None = flat_vol(self._equity_vol_quote, _DAY_COUNTER)
        self.fx_vol: BlackVolTermStructure | None = flat_vol(self._fx_vol_quote, _DAY_COUNTER)
        self.correlation: SimpleQuote | None = SimpleQuote(0.4)

    def bump(self) -> None:
        """``bumpMarketData``."""
        self.local_ccy_interest.link_to(flat_rate(0.04, _DAY_COUNTER))
        self.dividend.link_to(flat_rate(0.01, _DAY_COUNTER))
        self.quanto_ccy_interest.link_to(flat_rate(0.03, _DAY_COUNTER))
        self._equity_vol_quote.set_value(0.45)
        self._fx_vol_quote.set_value(0.25)
        self.spot.set_value(8710.0)

    def cash_flow(
        self,
        index: EquityIndex | None = None,
        *,
        start: Date | None = None,
        end: Date | None = None,
        use_quanto_pricer: bool = True,
    ) -> EquityCashFlow:
        start, end = start or date(5, JAN, 2023), end or date(5, APR, 2023)
        cf = EquityCashFlow(self.notional, index or self.equity_index, start, end, end)
        if use_quanto_pricer:
            pricer = EquityQuantoCashFlowPricer(
                self.quanto_ccy_interest, self.equity_vol, self.fx_vol, self.correlation
            )
            cf.set_pricer(pricer)
        return cf


def test_simple_equity_cash_flow() -> None:
    common = _CommonVars()
    cf = common.cash_flow(use_quanto_pricer=False)
    index_start = common.equity_index.fixing(cf.base_date())
    index_end = common.equity_index.fixing(cf.fixing_date())
    checks = Checks()
    checks.close(cf.amount(), (index_end / index_start - 1.0) * common.notional, _TOLERANCE, "amount")
    checks.done()


@pytest.mark.parametrize(("include_dividend", "bump_data"), [(True, False), (False, False), (False, True)])
def test_quanto_correction(include_dividend: bool, bump_data: bool) -> None:
    """Also after a change of the market, of which the observers have to be told."""
    common = _CommonVars()
    index = common.equity_index
    cf = common.cash_flow(index if include_dividend else index.clone(common.local_ccy_interest, None, common.spot))
    if bump_data:
        cf.amount()
        common.bump()

    strike = index.fixing(cf.fixing_date())
    index_start = index.fixing(cf.base_date())
    time = common.local_ccy_interest.time_from_reference(cf.fixing_date())
    rf = common.local_ccy_interest.zero_rate(time, Compounding.Continuous).rate()
    q = common.dividend.zero_rate(time, Compounding.Continuous).rate() if include_dividend else 0.0
    assert common.equity_vol is not None
    assert common.fx_vol is not None
    assert common.correlation is not None
    equity_vol = common.equity_vol.black_vol(cf.fixing_date(), strike)
    fx_vol = common.fx_vol.black_vol(cf.fixing_date(), 1.0)
    rho = common.correlation.value()
    quanto_forward = common.spot.value() * math.exp((rf - q - rho * equity_vol * fx_vol) * time)
    checks = Checks()
    checks.close(cf.amount(), (quanto_forward / index_start - 1.0) * common.notional, _TOLERANCE, "amount")
    checks.done()


def _check_raised_error(cf: EquityCashFlow, message: str) -> None:
    with pytest.raises(LibraryException) as error:
        cf.amount()
    assert message in str(error.value)


def test_error_when_base_date_after_fixing_date() -> None:
    cf = _CommonVars().cash_flow(start=date(5, APR, 2023), end=date(5, JAN, 2023))
    _check_raised_error(cf, "Fixing date cannot fall before base date.")


def test_error_when_quanto_curve_handle_is_empty() -> None:
    common = _CommonVars()
    cf = common.cash_flow()
    common.quanto_ccy_interest.reset()
    _check_raised_error(cf, "Quanto currency term structure handle cannot be empty.")


def test_error_when_equity_vol_handle_is_empty() -> None:
    common = _CommonVars()
    common.equity_vol = None
    _check_raised_error(common.cash_flow(), "Equity volatility term structure handle cannot be empty.")


def test_error_when_fx_vol_handle_is_empty() -> None:
    common = _CommonVars()
    common.fx_vol = None
    _check_raised_error(common.cash_flow(), "FX volatility term structure handle cannot be empty.")


def test_error_when_correlation_handle_is_empty() -> None:
    common = _CommonVars()
    common.correlation = None
    _check_raised_error(common.cash_flow(), "Correlation handle cannot be empty.")


def test_error_when_inconsistent_market_data_reference_date() -> None:
    common = _CommonVars()
    cf = common.cash_flow()
    common.quanto_ccy_interest.link_to(flat_rate(0.02, _DAY_COUNTER, date(26, JAN, 2023)))
    _check_raised_error(
        cf, "Quanto currency term structure, equity and FX volatility need to have the same reference date."
    )
