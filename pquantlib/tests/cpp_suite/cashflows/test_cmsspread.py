"""Coupons on the spread of two CMS rates: their fixings, and their rates against a simulation.

# C++ parity: test-suite/cmsspread.cpp (v1.44.1).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.lognormal_cms_spread_pricer import LognormalCmsSpreadPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.coupons.cms_spread_coupon import CappedFlooredCmsSpreadCoupon
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.elementwise import exp
from pquantlib.math.matrixutilities.pseudo_sqrt import pseudo_sqrt
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date

from ._tools import FEB, Checks, date, set_evaluation_date, years


class _Pricers:
    """The pricers of the CMS coupons and of the spread coupons for one volatility."""

    def __init__(self, data: _TestData, volatility: float, volatility_type: VolatilityType, shift: float) -> None:
        self.volatility = ConstantSwaptionVolatility(
            reference_date=data.ref_date,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            volatility=volatility,
            day_counter=Actual365Fixed(),
            volatility_type=volatility_type,
            shift=shift,
        )
        self.cms = LinearTsrPricer(self.volatility, SimpleQuote(0.01), data.curve)
        self.spread = LognormalCmsSpreadPricer(self.cms, SimpleQuote(data.correlation), data.curve, 32)


class _TestData:
    correlation = 0.6

    def __init__(self) -> None:
        self.ref_date = date(23, FEB, 2018)
        set_evaluation_date(self.ref_date)
        self.curve = FlatForward(self.ref_date, 0.02, Actual365Fixed())
        self.lognormal = _Pricers(self, 0.20, VolatilityType.ShiftedLognormal, 0.0)
        self.shifted_lognormal = _Pricers(self, 0.10, VolatilityType.ShiftedLognormal, 0.01)
        self.normal = _Pricers(self, 0.0075, VolatilityType.Normal, 0.01)
        self.cms10y = EuriborSwapIsdaFixA(years(10), self.curve, self.curve)
        self.cms2y = EuriborSwapIsdaFixA(years(2), self.curve, self.curve)
        self.cms10y2y = SwapSpreadIndex("cms10y2y", self.cms10y, self.cms2y)


def test_fixings() -> None:
    d = _TestData()
    cms10y, cms2y, spread = d.cms10y, d.cms2y, d.cms10y2y
    settings = ObservableSettings()
    settings.enforces_todays_historic_fixings = False
    checks = Checks()

    def check(day: Date, when: str) -> None:
        checks.equal(spread.fixing(day), cms10y.fixing(day) - cms2y.fixing(day), "fixing", when)

    with pytest.raises(LibraryException):
        spread.fixing(d.ref_date - 1)
    check(d.ref_date, "without a stored fixing")
    cms10y.add_fixing(d.ref_date, 0.05)
    check(d.ref_date, "with one stored fixing")
    cms2y.add_fixing(d.ref_date, 0.04)
    check(d.ref_date, "with both fixings stored")
    check(TARGET().adjust(d.ref_date + years(1)), "in the future")
    IndexManager().clear_histories()

    settings.enforces_todays_historic_fixings = True
    with pytest.raises(LibraryException):
        spread.fixing(d.ref_date)
    cms10y.add_fixing(d.ref_date, 0.05)
    with pytest.raises(LibraryException):
        spread.fixing(d.ref_date)
    cms2y.add_fixing(d.ref_date, 0.04)
    check(d.ref_date, "with both fixings stored, as enforced")
    checks.done()


def _simulated_rates(
    coupons: tuple[CmsCoupon, CmsCoupon], pricers: _Pricers, correlation: float, deviates: Array
) -> Array:
    """The difference of the two rates for each pair of normal deviates."""
    vol = pricers.volatility
    fixing_dates = [coupon.fixing_date() for coupon in coupons]
    tenors = [coupon.swap_index().tenor() for coupon in coupons]
    atm_rates = [coupon.index_fixing() for coupon in coupons]
    adjusted_rates = [coupon.adjusted_fixing() for coupon in coupons]
    variances = [
        vol.black_variance(d, tenor, rate) for d, tenor, rate in zip(fixing_dates, tenors, atm_rates, strict=True)
    ]
    covariance = math.sqrt(variances[0] * variances[1]) * correlation
    root = pseudo_sqrt(np.array([[variances[0], covariance], [covariance, variances[1]]]))
    rates: list[Array] = []
    for i in range(2):
        z = root[i, 0] * deviates[:, 0] + root[i, 1] * deviates[:, 1]
        if vol.volatility_type() == VolatilityType.ShiftedLognormal:
            shift = vol.shift(fixing_dates[i], tenors[i])
            drift = math.log((adjusted_rates[i] + shift) / (atm_rates[i] + shift)) - 0.5 * variances[i]
            rates.append((atm_rates[i] + shift) * exp(z + drift) - shift)
        else:
            rates.append(z + adjusted_rates[i])
    return rates[0] - rates[1]


def test_coupon_pricing() -> None:
    d = _TestData()
    cms10y, cms2y, spread = d.cms10y, d.cms2y, d.cms10y2y
    checks = Checks()

    # 100 times the epsilon of C++ is taken as a percentage
    epsilon_percent = 100.0 * 2.220446049250313e-16
    value_date = spread.value_date(d.ref_date)
    pay_date = value_date + years(1)
    cms_10y_coupon, cms_2y_coupon = (
        CmsCoupon(pay_date, 10000.0, value_date, pay_date, index.fixing_days(), index, day_counter=Actual360())
        for index in (cms10y, cms2y)
    )
    spread_coupon = CmsSpreadCoupon(
        pay_date, 10000.0, value_date, pay_date, spread.fixing_days(), spread, day_counter=Actual360()
    )
    checks.equal(spread_coupon.fixing_date(), d.ref_date, "fixing date")
    cms_10y_coupon.set_pricer(d.lognormal.cms)
    cms_2y_coupon.set_pricer(d.lognormal.cms)
    spread_coupon.set_pricer(d.lognormal.spread)

    def check_rate(when: str) -> None:
        expected = cms_10y_coupon.rate() - cms_2y_coupon.rate()
        checks.close_percent(spread_coupon.rate(), expected, epsilon_percent, "rate", when)

    check_rate("without a stored fixing")
    cms10y.add_fixing(d.ref_date, 0.05)
    check_rate("with one stored fixing")
    cms2y.add_fixing(d.ref_date, 0.03)
    check_rate("with both fixings stored")
    IndexManager().clear_histories()

    start, end = date(23, FEB, 2028), date(23, FEB, 2029)
    coupons = (
        CmsCoupon(end, 10000.0, start, end, 2, cms10y, day_counter=Actual360()),
        CmsCoupon(end, 10000.0, start, end, 2, cms2y, day_counter=Actual360()),
    )
    spread_coupons = {
        (cap, floor): CappedFlooredCmsSpreadCoupon(
            end, 10000.0, start, end, 2, spread, cap=cap, floor=floor, day_counter=Actual360()
        )
        for cap, floor in ((None, None), (0.03, None), (None, 0.01), (0.03, 0.01))
    }
    deviates = InverseCumulativeNormal.standard_values(SobolRsg(2, 42).next_sequences(1000000))
    for name, pricers in (
        ("lognormal", d.lognormal),
        ("shifted lognormal", d.shifted_lognormal),
        ("normal", d.normal),
    ):
        for coupon in coupons:
            coupon.set_pricer(pricers.cms)
        simulated = _simulated_rates(coupons, pricers, d.correlation, deviates)
        for (cap, floor), coupon in spread_coupons.items():
            coupon.set_pricer(pricers.spread)
            paid = np.clip(simulated, -math.inf if floor is None else floor, math.inf if cap is None else cap)
            checks.close(coupon.rate(), float(np.mean(paid)), 1e-6, name, "volatility, cap", cap, "floor", floor)
    checks.done()
