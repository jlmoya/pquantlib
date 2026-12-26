"""The CMS spread pricer on a volatility cube, also with volatilities of another type or shift, against C++.

Reference: ``migration-harness/cpp/probes/java/cashflows/cms_spread_cube_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.lognormal_cms_spread_pricer import LognormalCmsSpreadPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.coupons.cms_spread_coupon import CappedFlooredCmsSpreadCoupon
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.interpolated_swaption_volatility_cube import (
    InterpolatedSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/cashflows/cms/spread/cube")["cases"]}
_TODAY = Date.from_ymd(23, Month.February, 2018)
_LIMITS = ((None, None), (0.01, None), (None, 0.002), (0.01, 0.002), (None, -0.004))


def _years(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in numbers]


class _Market:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.curve = FlatForward(_TODAY, 0.02, Actual365Fixed())
        self.cms10y, self.cms2y = (EuriborSwapIsdaFixA(t, self.curve, self.curve) for t in _years(10, 2))
        self.index = SwapSpreadIndex("cms10y2y", self.cms10y, self.cms2y)

    def matrix(self, name: str) -> SwaptionVolatilityMatrix:
        level = 0.25 if name == "lognormal" else 0.0060
        return SwaptionVolatilityMatrix(
            reference_date=_TODAY,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            option_tenors=_years(1, 10, 30),
            swap_tenors=_years(2, 10, 30),
            volatilities=[[level * (1.0 - 0.05 * i - 0.03 * j) for j in range(3)] for i in range(3)],
            day_counter=Actual365Fixed(),
            volatility_type=VolatilityType.ShiftedLognormal if name == "lognormal" else VolatilityType.Normal,
        )

    def cube(self, name: str) -> InterpolatedSwaptionVolatilityCube:
        lognormal_smile, normal_smile = (0.04, 0.01, 0.0, -0.005, -0.005), (0.001, 0.0002, 0.0, 0.0001, 0.0001)
        smile = lognormal_smile if name == "lognormal" else normal_smile
        cube = InterpolatedSwaptionVolatilityCube(
            atm_vol_structure=self.matrix(name),
            option_tenors=_years(1, 10, 30),
            swap_tenors=_years(2, 10, 30),
            strike_spreads=(-0.015, -0.005, 0.0, 0.005, 0.02),
            vol_spreads=[[SimpleQuote(s * (1.0 - 0.2 * j)) for s in smile] for _ in range(3) for j in range(3)],
            swap_index_base=self.cms10y,
            short_swap_index_base=self.cms2y,
        )
        cube.enable_extrapolation()
        return cube

    def coupon(self, cap: float | None = None, floor: float | None = None) -> CappedFlooredCmsSpreadCoupon:
        start, end = Date.from_ymd(23, Month.February, 2028), Date.from_ymd(23, Month.February, 2029)
        return CappedFlooredCmsSpreadCoupon(
            end, 10000.0, start, end, 2, self.index, cap=cap, floor=floor, day_counter=Actual360()
        )


@pytest.mark.parametrize("name", list(_CASES))
def test_rates_on_a_cube(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]["rates"]
    market = _Market()
    cms_pricer = LinearTsrPricer(market.cube(inputs["cube"]), SimpleQuote(0.01), market.curve)
    if inputs["type"] == "inherited":
        pricer = LognormalCmsSpreadPricer(cms_pricer, SimpleQuote(0.6), market.curve, 32)
    else:
        volatility_type = VolatilityType.Normal if inputs["type"] == "normal" else VolatilityType.ShiftedLognormal
        pricer = LognormalCmsSpreadPricer(
            cms_pricer, SimpleQuote(0.6), market.curve, 32, volatility_type, inputs["shift1"], inputs["shift2"]
        )
    for (cap, floor), rate in zip(_LIMITS, expected, strict=True):
        coupon = market.coupon(cap, floor)
        coupon.set_pricer(pricer)
        if rate is None:  # C++ has the logarithm of a negative number
            assert math.isnan(coupon.rate())
        else:
            tight(coupon.rate(), rate)


def test_a_matrix_cannot_give_another_volatility_type() -> None:
    market = _Market()
    cms_pricer = LinearTsrPricer(market.matrix("lognormal"), SimpleQuote(0.01), market.curve)
    pricer = LognormalCmsSpreadPricer(cms_pricer, SimpleQuote(0.6), market.curve, 32, VolatilityType.Normal)
    coupon = market.coupon()
    coupon.set_pricer(pricer)
    with pytest.raises(LibraryException, match="the volatility type must be inherited"):
        coupon.rate()
