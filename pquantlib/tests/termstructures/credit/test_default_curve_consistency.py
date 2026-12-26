"""Default curves give back the quotes they were made from: C++ ``defaultprobabilitycurves.cpp`` (v1.44.1).

# C++ parity: testFlatHazardConsistency, testFlatDensityConsistency, testLinearDensityConsistency,
# testLogLinearSurvivalConsistency and testUpfrontBootstrap (:153-398). The tolerance of C++ is 1e-6; 1e-12 holds.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide, cds_maturity
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper, UpfrontCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import DefaultDensity, HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_RECOVERY = 0.4
_SETTLEMENT_DAYS = 1
_TOLERANCE = 1.0e-12


def _schedule(start: Any, end: Any, convention: BusinessDayConvention, rule: DateGeneration) -> Schedule:
    return Schedule.from_rule(
        effective_date=start,
        termination_date=end,
        tenor=Period.from_frequency(Frequency.Quarterly),
        calendar=TARGET(),
        convention=convention,
        termination_date_convention=BusinessDayConvention.Unadjusted,
        rule=rule,
        end_of_month=False,
    )


def _check_spreads(traits: type, interpolator: Any) -> None:
    today = ObservableSettings().evaluation_date_or_today()
    calendar, convention, rule = TARGET(), BusinessDayConvention.Following, DateGeneration.TwentiethIMM
    day_counter = Thirty360(Convention.BondBasis)
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    quotes = [(1, 0.005), (2, 0.006), (3, 0.007), (5, 0.009)]
    helpers = [
        SpreadCdsHelper(
            quote, Period(n, TimeUnit.Years), _SETTLEMENT_DAYS, calendar, Frequency.Quarterly, convention, rule,
            day_counter, _RECOVERY, discount,
        )
        for n, quote in quotes
    ]
    curve = PiecewiseDefaultCurve(traits, today, helpers, day_counter, interpolator=interpolator)
    ObservableSettings().include_todays_cash_flows = True
    for n, quote in quotes:
        protection_start = today + _SETTLEMENT_DAYS
        schedule = _schedule(
            calendar.adjust(protection_start, convention), today + Period(n, TimeUnit.Years), convention, rule
        )
        cds = CreditDefaultSwap(
            ProtectionSide.Buyer, 1.0, quote, schedule, convention, day_counter, True, True, protection_start
        )
        cds.set_pricing_engine(MidPointCdsEngine(curve, _RECOVERY, discount))
        assert __import__('tolspy3').under((cds.fair_spread()), (quote), (_TOLERANCE), False, 'pquantlib/tests/termstructures/credit/test_default_curve_consistency.py:75'), n


def _check_upfronts(traits: type, interpolator: Any) -> None:
    settings = ObservableSettings()
    today = settings.evaluation_date_or_today()
    calendar, convention, rule = TARGET(), BusinessDayConvention.ModifiedFollowing, DateGeneration.CDS
    fixed_rate, upfront_settlement_days = 0.05, 3
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    quotes = [(2, 0.01), (3, 0.02), (5, 0.04), (7, 0.06)]
    helpers = [
        UpfrontCdsHelper(
            quote, fixed_rate, Period(n, TimeUnit.Years), _SETTLEMENT_DAYS, calendar, Frequency.Quarterly, convention,
            rule, Actual360(), _RECOVERY, discount, upfront_settlement_days, True, True, None,
            Actual360(include_last_day=True),
        )
        for n, quote in quotes
    ]
    curve = PiecewiseDefaultCurve(
        traits, today, helpers, Thirty360(Convention.BondBasis), interpolator=interpolator
    )
    saved = settings.include_todays_cash_flows
    settings.include_todays_cash_flows = True
    for n, quote in quotes:
        protection_start = today + _SETTLEMENT_DAYS
        cds = CreditDefaultSwap.with_upfront(
            ProtectionSide.Buyer, 1.0, quote, fixed_rate,
            _schedule(protection_start, cds_maturity(today, Period(n, TimeUnit.Years), rule), convention, rule),
            convention, Actual360(), True, True, protection_start,
            calendar.advance(today, upfront_settlement_days, TimeUnit.Days, convention), None,
            Actual360(include_last_day=True), True,
        )
        cds.set_pricing_engine(MidPointCdsEngine(curve, _RECOVERY, discount, True))
        assert __import__('tolspy3').under((cds.fair_upfront()), (quote), (_TOLERANCE), False, 'pquantlib/tests/termstructures/credit/test_default_curve_consistency.py:108'), n
    settings.include_todays_cash_flows = saved


_both = pytest.mark.parametrize("check", [_check_spreads, _check_upfronts], ids=["spread", "upfront"])


@_both
def test_flat_hazard_consistency(check: Any) -> None:
    check(HazardRate, BackwardFlatInterpolation)


@_both
def test_flat_density_consistency(check: Any) -> None:
    check(DefaultDensity, BackwardFlatInterpolation)


@_both
def test_linear_density_consistency(check: Any) -> None:
    check(DefaultDensity, LinearInterpolation)


@_both
def test_log_linear_survival_consistency(check: Any) -> None:
    check(SurvivalProbability, LogLinearInterpolation)


def test_upfront_bootstrap() -> None:
    """The helper counts an upfront paid today even if the settings do not, and leaves them as they were."""
    ObservableSettings().include_todays_cash_flows = False
    _check_upfronts(HazardRate, BackwardFlatInterpolation)
    assert ObservableSettings().include_todays_cash_flows is False
