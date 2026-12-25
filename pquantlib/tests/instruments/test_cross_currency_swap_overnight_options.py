"""Cross-currency swaps with the options of their overnight legs.

C++ probe: migration-harness/cpp/probes/v143_inst_xccyovernight/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.const_notional_cross_currency_swap import ConstNotionalCrossCurrencySwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REFERENCE = load("v143/inst/xccyovernight")
_TODAY = Date.from_ymd(28, Month.January, 2026)
_MODIFIED = BusinessDayConvention.ModifiedFollowing


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _schedule(months: int) -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(12, Month.January, 2026),
        Date.from_ymd(12, Month.January, 2028),
        Period(months, TimeUnit.Months),
        TARGET(),
        _MODIFIED,
        _MODIFIED,
        DateGeneration.Backward,
        False,
    )


class _Market:
    def __init__(self) -> None:
        self.eur = FlatForward.from_rate(_TODAY, 0.021, Actual365Fixed())
        self.usd = FlatForward.from_rate(_TODAY, 0.037, Actual365Fixed())
        self.estr = Estr(self.eur)
        self.sofr = Sofr(self.usd)
        first = Date.from_ymd(1, Month.December, 2025)
        for k in range(_TODAY - first):
            d = first + k
            if self.estr.is_valid_fixing_date(d):
                self.estr.add_fixing(d, 0.019 + 0.0001 * (k % 7))
            if self.sofr.is_valid_fixing_date(d):
                self.sofr.add_fixing(d, 0.036 + 0.0001 * (k % 5))
        self.engine = DiscountingConstNotionalCrossCurrencySwapEngine(
            USDCurrency(), self.usd, EURCurrency(), self.eur, SimpleQuote(1.17)
        )


def _options(side: str, o: dict[str, Any]) -> dict[str, Any]:
    result = {f"{side}_{key}": value for key, value in o.items() if key != "simple"}
    result[f"{side}_averaging_method"] = RateAveraging.Simple if o["simple"] else RateAveraging.Compound
    return result


def _check(
    make: Callable[[], ConstNotionalCrossCurrencySwap], market: _Market, case: dict[str, Any], *fair: str
) -> None:
    def npv() -> tuple[ConstNotionalCrossCurrencySwap, float]:
        swap = make()
        swap.set_pricing_engine(market.engine)
        return swap, swap.npv()

    if "error" in case:
        with pytest.raises(LibraryException) as e:
            npv()
        assert str(e.value) == case["error"]
        return
    swap, value = npv()
    for i in (0, 1):
        assert [cf.date().serial_number() for cf in swap.leg(i)] == [d for d, _ in case["legs"][i]]
        for cf, (_, amount) in zip(swap.leg(i), case["legs"][i], strict=True):
            tolerance.tight(cf.amount(), amount)
        tolerance.tight(swap.leg_npv(i), case["leg_npv"][i])
        tolerance.tight(swap.leg_bps(i), case["leg_bps"][i])
    tolerance.tight(value, case["npv"])
    for name in fair:
        tolerance.tight(getattr(swap, name)(), case[name])


@pytest.mark.parametrize("case", _REFERENCE["basis"])
def test_basis_swap(case: dict[str, Any]) -> None:
    market = _Market()

    def make() -> ConstNotionalCrossCurrencyBasisSwap:
        return ConstNotionalCrossCurrencyBasisSwap(
            100.0,
            EURCurrency(),
            _schedule(3),
            market.estr,
            0.0015,
            1.1,
            117.0,
            USDCurrency(),
            _schedule(6),
            market.sofr,
            0.0005,
            1.0,
            2,
            1,
            telescopic_value_dates=case["telescopic"],
            **_options("pay", case["pay"]),
            **_options("rec", case["rec"]),
        )

    _check(make, market, case, "fair_pay_spread", "fair_rec_spread")


@pytest.mark.parametrize("case", _REFERENCE["fixed_vs_floating"])
def test_fixed_vs_floating_swap(case: dict[str, Any]) -> None:
    market = _Market()

    def make() -> ConstNotionalCrossCurrencyFixedVsFloatingSwap:
        return ConstNotionalCrossCurrencyFixedVsFloatingSwap(
            SwapType.Payer,
            100.0,
            EURCurrency(),
            _schedule(12),
            0.022,
            Actual365Fixed(),
            _MODIFIED,
            1,
            TARGET(),
            117.0,
            USDCurrency(),
            _schedule(3),
            market.sofr,
            0.0005,
            _MODIFIED,
            2,
            TARGET(),
            telescopic_value_dates=case["telescopic"],
            **_options("float", case["float"]),
        )

    _check(make, market, case, "fair_rate", "fair_spread")
