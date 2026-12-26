"""The Hagan pricers of CMS coupons for every yield curve model, against C++.

Reference: ``migration-harness/cpp/probes/java/cashflows/cms_pricers_probe.cpp``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.conundrum_pricer import (
    AnalyticHaganPricer,
    ConundrumIntegrand,
    NumericHaganPricer,
    YieldCurveModel,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import (
    ConstantSwaptionVolatility,
)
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

_CASES: dict[str, Any] = {
    c["name"]: c
    for c in load("java/cashflows/cms/pricers")["cases"]
    if not c["name"].startswith("Linear")
}
_TODAY = Date.from_ymd(28, Month.January, 2010)
_VOLATILITIES = {
    "lognormal": (0.20, VolatilityType.ShiftedLognormal),
    "normal": (0.008, VolatilityType.Normal),
}
_MODELS = {
    "Standard": YieldCurveModel.Standard,
    "ExactYield": YieldCurveModel.ExactYield,
    "ParallelShifts": YieldCurveModel.ParallelShifts,
    "NonParallelShifts": YieldCurveModel.NonParallelShifts,
}


def _coupon(inputs: dict[str, Any]) -> CmsCoupon:
    calendar = TARGET()
    curve = FlatForward.from_rate(_TODAY, 0.04, Actual360())
    index = EuriborSwapIsdaFixA(Period(inputs["tenor_years"], TimeUnit.Years), curve)
    start = calendar.advance(_TODAY, inputs["start_months"], TimeUnit.Months)
    end = calendar.advance(start, inputs["months"], TimeUnit.Months)
    coupon = CmsCoupon(
        end,
        100000.0,
        start,
        end,
        2,
        index,
        inputs["gearing"],
        inputs["spread"],
        None,
        None,
        Actual360(),
    )
    if coupon.fixing_date() < _TODAY:
        index.add_fixing(coupon.fixing_date(), 0.043, force_overwrite=True)
    return coupon


@pytest.mark.parametrize("pricer", [AnalyticHaganPricer, NumericHaganPricer])
def test_hagan_pricer_without_volatility(
    pricer: type[AnalyticHaganPricer | NumericHaganPricer],
) -> None:
    ObservableSettings().evaluation_date = _TODAY
    coupon = _coupon(next(iter(_CASES.values()))["inputs"])
    with pytest.raises(LibraryException, match=r"^empty Handle cannot be dereferenced$"):
        pricer(None, YieldCurveModel.Standard, SimpleQuote(0.01)).initialize(coupon)


@pytest.mark.parametrize("name", list(_CASES))
def test_hagan_pricer(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    ObservableSettings().evaluation_date = _TODAY
    volatility, kind = _VOLATILITIES[inputs["volatility"]]
    surface = ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=volatility,
        day_counter=Actual365Fixed(),
        volatility_type=kind,
    )
    method, model = inputs["pricer"].split()
    reversion = SimpleQuote(inputs["reversion"])
    pricer: AnalyticHaganPricer | NumericHaganPricer
    if method == "Analytic":
        pricer = AnalyticHaganPricer(surface, _MODELS[model], reversion)
    elif method == "Numeric":
        pricer = NumericHaganPricer(surface, _MODELS[model], reversion)
    else:
        pricer = NumericHaganPricer(surface, _MODELS[model], reversion, 0.0, 1.0, 1.0e-10, 0.3)
    pricer.initialize(_coupon(inputs))
    tight(pricer.swaplet_price(), expected["swaplet_price"])
    tight(pricer.swaplet_rate(), expected["swaplet_rate"])
    tight(pricer.caplet_rate(0.042), expected["caplet_rate"])
    tight(pricer.floorlet_rate(0.042), expected["floorlet_rate"])
    for strike, caplet, floorlet in zip(
        inputs["strikes"], expected["caplets"], expected["floorlets"], strict=True
    ):
        if caplet is not None:
            tight(pricer.caplet_price(strike), caplet)
            tight(pricer.floorlet_price(strike), floorlet)


def test_refine_integration() -> None:
    case = next(row for row in load("java/methods/public/methods")["cases"] if row["name"] == "refinement")
    pricer = NumericHaganPricer(None, YieldCurveModel.Standard, SimpleQuote(0.01))
    integrand = Mock(spec=ConundrumIntegrand)
    assert pricer.refine_integration(case["inputs"], integrand) == case["expected"]
    integrand.assert_not_called()
