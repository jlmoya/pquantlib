"""IsdaCdsEngine against C++: flags, curve pairs, flow dates and preconditions.

Probe source: migration-harness/cpp/probes/v143_pe_isdacds/probe.cpp
Reference:    migration-harness/references/v143/pe/isdacds.json
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.claim import Claim
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.forward_flat import ForwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.isda_cds_engine import (
    AccrualBias,
    ForwardsInCouponPeriod,
    IsdaCdsEngine,
    NumericalFix,
)
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.interpolated_default_density_curve import (
    InterpolatedDefaultDensityCurve,
)
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import (
    InterpolatedHazardRateCurve,
)
from pquantlib.termstructures.credit.interpolated_survival_probability_curve import (
    InterpolatedSurvivalProbabilityCurve,
)
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.interpolated_forward_curve import InterpolatedForwardCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, ZeroYield
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/pe/isdacds")
_DC = Actual365Fixed()
_DISCOUNTS = [1.0, 0.996, 0.985, 0.955, 0.9, 0.81, 0.62]
_RATES = [0.02, 0.025, 0.03, 0.028, 0.035, 0.04, 0.045]
_SURVIVAL = [1.0, 0.998, 0.99, 0.97, 0.92, 0.83, 0.65]
_HAZARD = [0.01, 0.012, 0.015, 0.02, 0.022, 0.03, 0.035]


class _HalfClaim(Claim):
    def amount(self, default_date: Date, notional: float, recovery_rate: float) -> float:
        del default_date
        return 0.5 * notional * (1.0 - recovery_rate)


def _nodes(d: Date) -> list[Date]:
    return [d, *(d + n for n in (60, 200, 500, 1100, 2000, 4000))]


def _short_nodes(d: Date) -> list[Date]:
    return [d, *(d + n for n in (200, 700, 1100))]


def _deposits(d: Date) -> list[DepositRateHelper]:
    return [
        DepositRateHelper(
            quote, Period(n, TimeUnit.Years), 0, WeekendsOnly(),
            BusinessDayConvention.Following, False, _DC, evaluation_date=d,
        )
        for n, quote in ((1, 0.030), (2, 0.034), (4, 0.036), (7, 0.041))
    ]


def _short_discount(d: Date) -> YieldTermStructure:
    curve = InterpolatedDiscountCurve(_short_nodes(d), _DISCOUNTS[:4], _DC)
    curve.enable_extrapolation()
    return curve


def _short_hazard(d: Date) -> DefaultProbabilityTermStructure:
    curve = InterpolatedHazardRateCurve(_short_nodes(d), _HAZARD[:4], _DC)
    curve.enable_extrapolation()
    return curve


_YIELD_CURVES: dict[str, Callable[[Date], YieldTermStructure]] = {
    "flat": lambda d: FlatForward.from_rate(d, 0.03, _DC),
    "flat_zero": lambda d: FlatForward.from_rate(d, 0.0, _DC),
    "flat_act360": lambda d: FlatForward.from_rate(d, 0.03, Actual360()),
    "discount": lambda d: InterpolatedDiscountCurve(
        _nodes(d), _DISCOUNTS, _DC, interpolator=LogLinearInterpolation
    ),
    "discount_short": _short_discount,
    "discount_linear": lambda d: InterpolatedDiscountCurve(
        _nodes(d), _DISCOUNTS, _DC, interpolator=LinearInterpolation
    ),
    "forward_backward_flat": lambda d: InterpolatedForwardCurve(
        _nodes(d), _RATES, _DC, interpolator=BackwardFlatInterpolation
    ),
    "forward_forward_flat": lambda d: InterpolatedForwardCurve(
        _nodes(d), _RATES, _DC, interpolator=ForwardFlatInterpolation
    ),
    "forward_linear": lambda d: InterpolatedForwardCurve(
        _nodes(d), _RATES, _DC, interpolator=LinearInterpolation
    ),
    "zero_linear": lambda d: InterpolatedZeroCurve(_nodes(d), _RATES, _DC),
    "piecewise_discount": lambda d: PiecewiseYieldCurve(Discount, d, _deposits(d), _DC),
    "piecewise_forward": lambda d: PiecewiseYieldCurve(
        ForwardRate, d, _deposits(d), _DC, interpolator=BackwardFlatInterpolation
    ),
    "piecewise_zero": lambda d: PiecewiseYieldCurve(ZeroYield, d, _deposits(d), _DC),
}

_CREDIT_CURVES: dict[str, Callable[[Date], DefaultProbabilityTermStructure]] = {
    "flat": lambda d: FlatHazardRate.from_rate(d, 0.02, _DC),
    "flat_tiny": lambda d: FlatHazardRate.from_rate(d, 1.0e-5, _DC),
    "flat_act360": lambda d: FlatHazardRate.from_rate(d, 0.02, Actual360()),
    "survival": lambda d: InterpolatedSurvivalProbabilityCurve(_nodes(d), _SURVIVAL, _DC),
    "survival_linear": lambda d: InterpolatedSurvivalProbabilityCurve(
        _nodes(d), _SURVIVAL, _DC, interpolator=LinearInterpolation
    ),
    "hazard": lambda d: InterpolatedHazardRateCurve(_nodes(d), _HAZARD, _DC),
    "hazard_short": _short_hazard,
    "hazard_linear": lambda d: InterpolatedHazardRateCurve(
        _nodes(d), _HAZARD, _DC, interpolator=LinearInterpolation
    ),
    "density": lambda d: InterpolatedDefaultDensityCurve(_nodes(d), _HAZARD, _DC),
}

_DAY_COUNTERS: dict[str, DayCounter] = {
    "act360": Actual360(),
    "act360inc": Actual360(include_last_day=True),
    "act365": Actual365Fixed(),
    "thirty360": Thirty360(Convention.BondBasis),
}


def _build(case: dict[str, Any]) -> CreditDefaultSwap:
    schedule = Schedule.from_rule(
        Date(case["start"]), Date(case["end"]), Period(3, TimeUnit.Months), WeekendsOnly(),
        BusinessDayConvention.Following, BusinessDayConvention.Unadjusted, DateGeneration.CDS, False,
    )
    day_counter = _DAY_COUNTERS[case["day_counter"]]
    claim = _HalfClaim() if case["claim"] == "half" else None
    side = ProtectionSide(case["side"])
    if case["has_upfront"]:
        cds = CreditDefaultSwap.with_upfront(
            side, 10_000_000.0, 0.03, 0.01, schedule, BusinessDayConvention.Following, day_counter,
            case["settles_accrual"], case["pays_at_default_time"], Date(case["protection_start"]),
            Date(case["upfront_date"]), claim, day_counter,
        )
    else:
        cds = CreditDefaultSwap(
            side, 10_000_000.0, 0.01, schedule, BusinessDayConvention.Following, day_counter,
            case["settles_accrual"], case["pays_at_default_time"], Date(case["protection_start"]),
            claim, day_counter,
        )
    curve_date = Date(case["curve_date"])
    cds.set_pricing_engine(
        IsdaCdsEngine(
            _CREDIT_CURVES[case["credit"]](curve_date),
            0.4,
            _YIELD_CURVES[case["yield"]](curve_date),
            case["include_settlement"],
            NumericalFix(case["numerical_fix"]),
            AccrualBias(case["accrual_bias"]),
            ForwardsInCouponPeriod(case["forwards_in_coupon_period"]),
        )
    )
    return cds


@pytest.mark.parametrize("key", list(_REF))
def test_isda_engine_matches_cpp(key: str) -> None:
    case = _REF[key]
    ObservableSettings().evaluation_date = Date.from_ymd(17, Month.June, 2026)
    cds = _build(case)
    if case["raises"]:
        # C++ writes "June 17th, 2026" where this port writes "2026-06-17".
        message = re.sub(r"[A-Z][a-z]+ \d+[a-z]+, \d{4}", "DATE", case["message"])
        with pytest.raises(
            LibraryException, match=re.escape(message).replace("DATE", r"\d{4}-\d{2}-\d{2}")
        ):
            cds.npv()
        return

    results: dict[str, Callable[[], float]] = {
        "npv": cds.npv,
        "fair_spread": cds.fair_spread,
        "fair_upfront": cds.fair_upfront,
        "coupon_leg_bps": cds.coupon_leg_bps,
        "coupon_leg_npv": cds.coupon_leg_npv,
        "default_leg_npv": cds.default_leg_npv,
        "upfront_npv": cds.upfront_npv,
        "upfront_bps": cds.upfront_bps,
        "accrual_rebate_npv": cds.accrual_rebate_npv,
    }
    for name, result in results.items():
        if case[name] is None:
            with pytest.raises(LibraryException, match="not available"):
                result()
        else:
            tolerance.tight(result(), case[name], reason=name)
