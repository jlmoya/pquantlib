"""Which pricers a coupon accepts, what is said of the others, and which pricer it has afterwards.

C++ probe: migration-harness/cpp/probes/v143_cf_setpricer/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.cashflows.average_bma_coupon import AverageBMACoupon
from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import (
    CappedFlooredCmsCoupon,
    CappedFlooredCoupon,
    CappedFlooredIborCoupon,
    CappedFlooredOvernightIndexedCoupon,
)
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.cashflows.coupon_pricer import (
    BlackIborCouponPricer,
    FloatingRateCouponPricer,
    set_coupon_pricer,
    set_coupon_pricers,
)
from pquantlib.cashflows.digital_cms_coupon import DigitalCmsCoupon
from pquantlib.cashflows.digital_coupon import DigitalCoupon
from pquantlib.cashflows.digital_ibor_coupon import DigitalIborCoupon
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.lognormal_cms_spread_pricer import LognormalCmsSpreadPricer
from pquantlib.cashflows.multiple_resets_coupon import (
    AveragingMultipleResetsPricer,
    CompoundingMultipleResetsPricer,
    MultipleResetsCoupon,
)
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.quanto_coupon_pricer import BlackIborQuantoCouponPricer
from pquantlib.cashflows.range_accrual import RangeAccrualFloatersCoupon, RangeAccrualPricerByBgm
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.stripped_capped_floored_coupon import StrippedCappedFlooredCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.coupons.cms_spread_coupon import CappedFlooredCmsSpreadCoupon
from pquantlib.experimental.coupons.digital_cms_spread_coupon import DigitalCmsSpreadCoupon
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("v143/cf/setpricer")
_TODAY = Date.from_ymd(15, Month.January, 2026)
_START = Date.from_ymd(16, Month.March, 2026)
_END = Date.from_ymd(16, Month.September, 2026)
_CONVENTION = BusinessDayConvention.ModifiedFollowing
_RATE = InterestRate(0.03, Actual365Fixed(), Compounding.Simple, Frequency.Annual)


def _schedule(tenor: Period) -> Schedule:
    return Schedule.from_rule(
        _START, _END, tenor, TARGET(), _CONVENTION, _CONVENTION, DateGeneration.Forward, False
    )


def _makers() -> dict[str, Callable[[], CashFlow]]:
    ObservableSettings().evaluation_date = _TODAY
    curve = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    euribor = Euribor(Period(6, TimeUnit.Months), curve)
    estr = Estr(curve)
    swap10 = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), curve)
    spread_index = SwapSpreadIndex(
        "CMS10Y-2Y", swap10, EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), curve)
    )

    def ibor() -> IborCoupon:
        return IborCoupon(_END, 1.0, _START, _END, 2, euribor)

    def cms() -> CmsCoupon:
        return CmsCoupon(_END, 1.0, _START, _END, 2, swap10)

    def cms_spread() -> CmsSpreadCoupon:
        return CmsSpreadCoupon(_END, 1.0, _START, _END, 2, spread_index)

    def overnight(averaging: RateAveraging = RateAveraging.Compound) -> OvernightIndexedCoupon:
        return OvernightIndexedCoupon(_END, 1.0, _START, _END, estr, averaging_method=averaging)

    def capped_ibor() -> CappedFlooredIborCoupon:
        return CappedFlooredIborCoupon(_END, 1.0, _START, _END, 2, euribor, 1.0, 0.0, 0.04)

    return {
        "simple_cash_flow": lambda: SimpleCashFlow(1.0, _END),
        "fixed": lambda: FixedRateCoupon(_END, 1.0, _RATE, _START, _END),
        "ibor": ibor,
        "capped_ibor": capped_ibor,
        "digital_ibor": lambda: DigitalIborCoupon(ibor(), 0.04),
        "cms": cms,
        "capped_cms": lambda: CappedFlooredCmsCoupon(_END, 1.0, _START, _END, 2, swap10, 1.0, 0.0, 0.04),
        "digital_cms": lambda: DigitalCmsCoupon(cms(), 0.04),
        "cms_spread": cms_spread,
        "capped_cms_spread": lambda: CappedFlooredCmsSpreadCoupon(
            _END, 1.0, _START, _END, 2, spread_index, 1.0, 0.0, 0.04
        ),
        "digital_cms_spread": lambda: DigitalCmsSpreadCoupon(cms_spread(), 0.04),
        "overnight": overnight,
        "overnight_simple": lambda: overnight(RateAveraging.Simple),
        "capped_overnight": lambda: CappedFlooredOvernightIndexedCoupon(overnight(), 0.04),
        "capped_overnight_simple": lambda: CappedFlooredOvernightIndexedCoupon(
            overnight(RateAveraging.Simple), 0.04
        ),
        "range_accrual": lambda: RangeAccrualFloatersCoupon(
            _END,
            1.0,
            euribor,
            _START,
            _END,
            2,
            Actual365Fixed(),
            1.0,
            0.0,
            _START,
            _END,
            _schedule(Period(1, TimeUnit.Days)),
            0.01,
            0.05,
        ),
        "multiple_resets": lambda: MultipleResetsCoupon(
            _END,
            1.0,
            _schedule(Period(3, TimeUnit.Months)),
            2,
            Euribor(Period(3, TimeUnit.Months), curve),
        ),
        "average_bma": lambda: AverageBMACoupon(_END, 1.0, _START, _END, BMAIndex(curve)),
        "capped/ibor": lambda: CappedFlooredCoupon(ibor(), 0.04),
        "capped/cms": lambda: CappedFlooredCoupon(cms(), 0.04),
        "capped/cms_spread": lambda: CappedFlooredCoupon(cms_spread(), 0.04),
        "capped/overnight": lambda: CappedFlooredCoupon(overnight(), 0.04),
        "digital/ibor": lambda: DigitalCoupon(ibor(), 0.04),
        "stripped/capped_ibor": lambda: StrippedCappedFlooredCoupon(capped_ibor()),
        "stripped/capped/cms": lambda: StrippedCappedFlooredCoupon(CappedFlooredCoupon(cms(), 0.04)),
    }


def _pricers() -> dict[str, FloatingRateCouponPricer]:
    vol = ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=_CONVENTION,
        volatility=0.2,
        day_counter=Actual365Fixed(),
    )
    quote = SimpleQuote(0.01)
    tsr = LinearTsrPricer(vol, quote)
    # none of these is asked for a price
    nothing = cast(Any, None)
    return {
        "black_ibor": BlackIborCouponPricer(),
        "quanto_ibor": BlackIborQuantoCouponPricer(nothing, quote, nothing),
        "linear_tsr": tsr,
        "cms_spread": LognormalCmsSpreadPricer(tsr, quote),
        "compounding": CompoundingOvernightIndexedCouponPricer(),
        "averaging": ArithmeticAveragedOvernightIndexedCouponPricer(),
        "black_compounding": BlackCompoundingOvernightIndexedCouponPricer(),
        "black_averaging": BlackAveragingOvernightIndexedCouponPricer(),
        "range_accrual": RangeAccrualPricerByBgm(0.5, nothing, nothing, True, True),
        "compounding_resets": CompoundingMultipleResetsPricer(),
        "averaging_resets": AveragingMultipleResetsPricer(),
    }


def _attached(cf: CashFlow, pricers: dict[str, FloatingRateCouponPricer]) -> list[str | None]:
    """The pricer of the coupon and the one of its underlying coupon; ``None`` also for one of its own."""

    def name(coupon: Any) -> str | None:
        if not isinstance(coupon, FloatingRateCoupon):
            return None
        return next((key for key, p in pricers.items() if p is coupon.pricer()), None)

    underlying = getattr(cf, "underlying", None)
    return [name(cf), name(underlying()) if underlying is not None else None]


def _error(action: Callable[[], None]) -> str | None:
    try:
        action()
    except LibraryException as e:
        return str(e)
    return None


@pytest.mark.parametrize("coupon", list(dict.fromkeys(c["coupon"] for c in _REF["one"])))
def test_one_pricer(coupon: str) -> None:
    make, pricers = _makers()[coupon], _pricers()
    cases = [c for c in _REF["one"] if c["coupon"] == coupon]
    assert [c["pricer"] for c in cases] == list(pricers)
    for case in cases:
        cf, pricer = make(), pricers[case["pricer"]]
        assert _error(lambda cf=cf, p=pricer: set_coupon_pricer([cf], p)) == case["error"], case["pricer"]
        assert _attached(cf, pricers) == case["attached"], case["pricer"]


@pytest.mark.parametrize("case", _REF["several"])
def test_several_pricers(case: dict[str, Any]) -> None:
    makers, pricers = _makers(), _pricers()
    leg = [makers[name]() for name in case["coupons"]]
    chosen = [pricers[name] for name in case["pricers"]]
    if case["first_matching"]:
        error = _error(lambda: set_coupon_pricers(leg, *chosen))
    else:
        error = _error(lambda: set_coupon_pricers(leg, chosen))
    assert error == case["error"]
    assert [_attached(cf, pricers) for cf in leg] == case["attached"]


def test_the_reference_is_complete() -> None:
    assert {c["coupon"] for c in _REF["one"]} == set(_makers())
    assert len(_REF["one"]) == len(_makers()) * len(_pricers()) == 275
