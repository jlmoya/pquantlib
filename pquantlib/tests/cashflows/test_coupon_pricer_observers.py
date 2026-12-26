"""A coupon follows the volatility, correlation and mean reversion of its pricer.

C++ probe: migration-harness/cpp/probes/v143_cf_pricerobservers/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import (
    CappedFlooredCmsCoupon,
    CappedFlooredIborCoupon,
    CappedFlooredOvernightIndexedCoupon,
)
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, FloatingRateCouponPricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.lognormal_cms_spread_pricer import LognormalCmsSpreadPricer
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.quanto_coupon_pricer import BlackIborQuantoCouponPricer
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.coupons.cms_spread_coupon import CappedFlooredCmsSpreadCoupon
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, YieldCurveModel
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {c["pricer"]: c for c in load("v143/cf/pricerobservers")["cases"]}
_TODAY = Date.from_ymd(15, Month.January, 2026)
_START = Date.from_ymd(16, Month.March, 2026)
_END = Date.from_ymd(16, Month.September, 2026)

_Steps = dict[str, Callable[[], object]]
_Case = tuple[FloatingRateCoupon, FloatingRateCouponPricer, _Steps]


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


def _bump(quote: SimpleQuote) -> Callable[[], object]:
    return lambda: quote.set_value(1.5 * quote.value())


def _caplet_vol(quote: SimpleQuote) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=quote,
        day_counter=Actual365Fixed(),
    )


def _swaption_vol(quote: SimpleQuote) -> ConstantSwaptionVolatility:
    return ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=quote,
        day_counter=Actual365Fixed(),
    )


def _curve(rate: float | SimpleQuote = 0.03) -> FlatForward:
    quote = rate if isinstance(rate, SimpleQuote) else SimpleQuote(rate)
    return FlatForward(_TODAY, quote, Actual365Fixed())


def _cms_index(years: int) -> EuriborSwapIsdaFixA:
    return EuriborSwapIsdaFixA(Period(years, TimeUnit.Years), _curve())


def _ibor(name: str) -> _Case:
    euribor = Euribor(Period(6, TimeUnit.Months), _curve())
    coupon = CappedFlooredIborCoupon(_END, 1.0, _START, _END, 2, euribor, 1.0, 0.0, 0.03)
    vol, other, fx, correlation = (SimpleQuote(x) for x in (0.2, 0.4, 0.1, 0.5))
    if name == "black_ibor":
        pricer = BlackIborCouponPricer(_caplet_vol(vol))
    else:
        fx_vol = BlackConstantVol(
            reference_date=_TODAY, calendar=TARGET(), day_counter=Actual365Fixed(), volatility=fx
        )
        pricer = BlackIborQuantoCouponPricer(fx_vol, correlation, _caplet_vol(vol))
    return coupon, pricer, {
        "vol": _bump(vol),
        "fx_vol": _bump(fx),
        "correlation": _bump(correlation),
        "set_vol": lambda: pricer.set_caplet_volatility(_caplet_vol(other)),
        "old_vol": _bump(vol),
        "new_vol": _bump(other),
    }


def _overnight(name: str) -> _Case:
    compound = name == "black_compounding"
    averaging = RateAveraging.Compound if compound else RateAveraging.Simple
    underlying = OvernightIndexedCoupon(
        _END, 1.0, _START, _END, Estr(_curve()), averaging_method=averaging
    )
    vol, other = SimpleQuote(0.2), SimpleQuote(0.4)
    make = (
        BlackCompoundingOvernightIndexedCouponPricer if compound else BlackAveragingOvernightIndexedCouponPricer
    )
    pricer = make(_caplet_vol(vol))
    return CappedFlooredOvernightIndexedCoupon(underlying, 0.03), pricer, {
        "vol": _bump(vol),
        "set_vol": lambda: pricer.set_caplet_volatility(_caplet_vol(other)),
        "old_vol": _bump(vol),
        "new_vol": _bump(other),
    }


def _cms(name: str) -> _Case:
    coupon = CappedFlooredCmsCoupon(_END, 1.0, _START, _END, 2, _cms_index(10), 1.0, 0.0, 0.03)
    vol, other, reversion, other_reversion, rate = (SimpleQuote(x) for x in (0.2, 0.4, 0.02, 0.05, 0.03))
    if name == "linear_tsr":
        pricer = LinearTsrPricer(_swaption_vol(vol), reversion, _curve(rate))
    else:
        pricer = AnalyticHaganPricer(_swaption_vol(vol), YieldCurveModel.ParallelShifts, reversion)
    return coupon, pricer, {
        "vol": _bump(vol),
        # LinearTsrPricer does not observe the mean reversion that it was constructed with
        "mean_reversion": _bump(reversion),
        "set_vol": lambda: pricer.set_swaption_volatility(_swaption_vol(other)),
        "old_vol": _bump(vol),
        "new_vol": _bump(other),
        "set_mean_reversion": lambda: pricer.set_mean_reversion(other_reversion),
        "old_mean_reversion": _bump(reversion),
        "new_mean_reversion": _bump(other_reversion),
        "discount": _bump(rate),
    }


def _cms_spread(_: str) -> _Case:
    index = SwapSpreadIndex("CMS10Y-2Y", _cms_index(10), _cms_index(2))
    coupon = CappedFlooredCmsSpreadCoupon(_END, 1.0, _START, _END, 2, index, 1.0, 0.0, 0.0001)
    vol, correlation, other = SimpleQuote(0.2), SimpleQuote(0.5), SimpleQuote(0.3)
    cms_pricer = LinearTsrPricer(_swaption_vol(vol), SimpleQuote(0.02), _curve())
    pricer = LognormalCmsSpreadPricer(cms_pricer, correlation, _curve(), 32)
    return coupon, pricer, {
        "vol": _bump(vol),
        "correlation": _bump(correlation),
        "set_correlation": lambda: pricer.set_correlation(other),
        "old_correlation": _bump(correlation),
        "new_correlation": _bump(other),
    }


_MAKERS: dict[str, Callable[[str], _Case]] = {
    "black_ibor": _ibor,
    "quanto_ibor": _ibor,
    "black_compounding": _overnight,
    "black_averaging": _overnight,
    "linear_tsr": _cms,
    "analytic_hagan": _cms,
    "cms_spread": _cms_spread,
}


@pytest.mark.parametrize("name", list(_CASES))
def test_coupon_follows_its_pricer(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    coupon, pricer, steps = _MAKERS[name](name)
    coupon.set_pricer(pricer)
    tolerance.tight(coupon.rate(), _CASES[name]["rate"], reason="before any change")
    for step in _CASES[name]["steps"]:
        counter = _Counter()
        pricer.register_with(counter)
        steps[step["step"]]()
        assert counter.count == step["notified"], step["step"]
        tolerance.tight(coupon.rate(), step["rate"], reason=step["step"])


def test_the_reference_is_complete() -> None:
    assert list(_CASES) == list(_MAKERS)


def test_indexed_coupon_flag_is_not_a_timing_adjustment() -> None:
    legacy_flag: Any = True
    with pytest.raises(TypeError, match="timing_adjustment"):
        BlackIborCouponPricer(None, legacy_flag)
    assert BlackIborCouponPricer(None, use_indexed_coupons=True).uses_indexed_coupons()
