"""Tests for the CMS-spread coupon family (W8-A cluster).

# C++ parity:
#   ql/experimental/coupons/swapspreadindex.hpp
#   ql/experimental/coupons/cmsspreadcoupon.hpp
#   ql/experimental/coupons/proxyibor.hpp

Cross-validates SwapSpreadIndex against
``migration-harness/references/cluster/w8a.json``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention as T360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.proxy_ibor import ProxyIbor
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load as load_reference
from pquantlib.testing.tolerance import exact, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.fixture
def reference_data() -> dict[str, Any]:
    return load_reference("cluster/w8a")


def _d(day: int, month: Month, year: int) -> Date:
    """Local (day, month, year) Date helper (C++ _d(d, m, y) order)."""
    return Date.from_ymd(day, month, year)


_TODAY = _d(15, Month.January, 2024)


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    """The evaluation date of the C++ probe."""
    ObservableSettings().evaluation_date = _TODAY


def _curve(rate: float = 0.03) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _swap_index(tenor_years: int, curve: FlatForward) -> SwapIndex:
    """Reproduce the probe's SwapIndex on Euribor6M."""
    euribor6m = Euribor.six_months(curve)
    return SwapIndex(
        "EuriborSwap",
        Period(tenor_years, TimeUnit.Years),
        2,
        EURCurrency(),
        TARGET(),
        Period(1, TimeUnit.Years),
        BusinessDayConvention.ModifiedFollowing,
        Thirty360(T360Convention.BondBasis),
        euribor6m,
        curve,
    )


# ---------------------------------------------------------------------------
# SwapSpreadIndex — cross-validated
# ---------------------------------------------------------------------------


def test_swap_spread_index_fixing(reference_data: dict[str, Any]) -> None:
    """fixing = g1*fix1 + g2*fix2 vs C++.
    """
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS10Y-2Y", s10, s2, 1.0, -1.0)

    fix = _d(15, Month.January, 2025)
    f1 = s10.fixing(fix, False)
    f2 = s2.fixing(fix, False)

    tight(f1, reference_data["ssi_fix1_10y"])
    tight(f2, reference_data["ssi_fix2_2y"])
    tight(idx.fixing(fix, False), reference_data["ssi_spread_fixing"])
    exact(idx.gearing1(), reference_data["ssi_gearing1"])
    exact(idx.gearing2(), reference_data["ssi_gearing2"])


def test_swap_spread_index_spread_equals_difference() -> None:
    """Spread fixing equals g1*f1 + g2*f2 computed independently."""
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS10Y-2Y", s10, s2, 1.0, -1.0)

    fix = _d(15, Month.January, 2025)
    expected = s10.fixing(fix, False) - s2.fixing(fix, False)
    tight(idx.fixing(fix, False), expected)


def test_swap_spread_index_custom_gearings() -> None:
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS", s10, s2, 2.0, -0.5)

    fix = _d(15, Month.January, 2025)
    expected = 2.0 * s10.fixing(fix, False) - 0.5 * s2.fixing(fix, False)
    tight(idx.fixing(fix, False), expected)


def test_swap_spread_index_name() -> None:
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS", s10, s2, 1.0, -1.0)
    # composite name with 4-decimal fixed gearings.
    assert "1.0000" in idx.name()
    assert "-1.0000" in idx.name()
    assert idx.name() == f"{s10.name()}(1.0000) + {s2.name()}(-1.0000)"


def test_swap_spread_index_inspectors() -> None:
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS", s10, s2)
    assert idx.swap_index1() is s10
    assert idx.swap_index2() is s2
    assert idx.gearing1() == 1.0
    assert idx.gearing2() == -1.0
    assert idx.allows_native_fixings() is False


def test_swap_spread_index_no_maturity() -> None:
    curve = _curve()
    idx = SwapSpreadIndex("CMS", _swap_index(10, curve), _swap_index(2, curve))
    with pytest.raises(LibraryException, match="single maturity"):
        idx.maturity_date(_d(15, Month.January, 2025))


def test_swap_spread_index_mismatched_fixing_days() -> None:
    """Compatibility requirement on fixing days is enforced."""
    curve = _curve()
    euribor6m = Euribor.six_months(curve)
    s_a = SwapIndex(
        "A", Period(10, TimeUnit.Years), 2, EURCurrency(), TARGET(),
        Period(1, TimeUnit.Years), BusinessDayConvention.ModifiedFollowing,
        Thirty360(T360Convention.BondBasis), euribor6m, curve,
    )
    s_b = SwapIndex(
        "B", Period(2, TimeUnit.Years), 1, EURCurrency(), TARGET(),
        Period(1, TimeUnit.Years), BusinessDayConvention.ModifiedFollowing,
        Thirty360(T360Convention.BondBasis), euribor6m, curve,
    )
    with pytest.raises(LibraryException, match="fixing days"):
        SwapSpreadIndex("CMS", s_a, s_b)


def test_swap_spread_index_without_past_fixings() -> None:
    curve = _curve()
    s10 = _swap_index(10, curve)
    s2 = _swap_index(2, curve)
    idx = SwapSpreadIndex("CMS", s10, s2)
    cal = TARGET()
    fix = cal.adjust(_d(10, Month.January, 2024))
    assert idx.past_fixing(fix) is None


# ---------------------------------------------------------------------------
# ProxyIbor — structural
# ---------------------------------------------------------------------------


def test_proxy_ibor_forecast() -> None:
    """forecastFixing = gearing * proxy * spread (note: multiplicative)."""
    curve = _curve()
    euribor6m = Euribor.six_months(curve)
    gearing = SimpleQuote(2.0)
    spread = SimpleQuote(1.5)
    proxy = ProxyIbor(
        "ProxyEuribor",
        Period(6, TimeUnit.Months),
        2,
        EURCurrency(),
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        False,
        Actual360(),
        gearing,
        euribor6m,
        spread,
    )
    fix = _d(15, Month.January, 2025)
    expected = 2.0 * euribor6m.fixing(fix) * 1.5
    tight(proxy.forecast_fixing(fix), expected)


def test_proxy_ibor_identity_gearing_spread() -> None:
    """gearing=1, spread=1 reproduces the proxied fixing."""
    curve = _curve()
    euribor6m = Euribor.six_months(curve)
    proxy = ProxyIbor(
        "ProxyEuribor", Period(6, TimeUnit.Months), 2, EURCurrency(), TARGET(),
        BusinessDayConvention.ModifiedFollowing, False, Actual360(),
        SimpleQuote(1.0), euribor6m, SimpleQuote(1.0),
    )
    fix = _d(15, Month.January, 2025)
    tight(proxy.forecast_fixing(fix), euribor6m.fixing(fix))


# ---------------------------------------------------------------------------
# CmsSpreadCoupon — structural shell
# ---------------------------------------------------------------------------


def test_cms_spread_coupon_construction() -> None:
    curve = _curve()
    idx = SwapSpreadIndex("CMS", _swap_index(10, curve), _swap_index(2, curve))
    cpn = CmsSpreadCoupon(
        payment_date=_d(15, Month.January, 2026),
        nominal=1.0e6,
        start_date=_d(15, Month.January, 2025),
        end_date=_d(15, Month.January, 2026),
        fixing_days=2,
        index=idx,
        gearing=1.0,
        spread=0.001,
        day_counter=Actual360(),
    )
    assert cpn.swap_spread_index() is idx
    assert cpn.nominal() == 1.0e6
    assert cpn.gearing() == 1.0
    assert cpn.spread() == 0.001


def test_cms_spread_coupon_rate_requires_pricer() -> None:
    """Without a pricer, rate() raises (pricing is a deferred carve-out)."""
    curve = _curve()
    idx = SwapSpreadIndex("CMS", _swap_index(10, curve), _swap_index(2, curve))
    cpn = CmsSpreadCoupon(
        payment_date=_d(15, Month.January, 2026),
        nominal=1.0e6,
        start_date=_d(15, Month.January, 2025),
        end_date=_d(15, Month.January, 2026),
        fixing_days=2,
        index=idx,
        day_counter=Actual360(),
    )
    with pytest.raises(LibraryException, match="pricer not set"):
        cpn.rate()
