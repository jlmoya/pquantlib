"""Default curves give back the quotes they were made from.

# C++ parity: test-suite/defaultprobabilitycurves.cpp (v1.44.1): testFlatHazardConsistency, testFlatDensityConsistency, testLinearDensityConsistency,
# testLogLinearSurvivalConsistency and testUpfrontBootstrap, with a tolerance of 1e-6. With each day of
# 2026 and 2027 as evaluation date C++ is within 2e-13, except on March, June, September and
# December 20th, when the swaps of the test mature a quarter before those of the helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide, cds_maturity
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings, SavedSettings
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper, UpfrontCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import DefaultDensity, HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_RECOVERY = 0.4
_SETTLEMENT_DAYS = 1
_TOLERANCE = 2.0e-13
_SPREADS = ((1, 0.005), (2, 0.006), (3, 0.007), (5, 0.009))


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


@contextmanager
def _spread_pricer(traits: type, interpolator: Any) -> Generator[Callable[[Date, int, float], float]]:
    today = ObservableSettings().evaluation_date_or_today()
    calendar, convention, rule = TARGET(), BusinessDayConvention.Following, DateGeneration.TwentiethIMM
    day_counter = Thirty360(Convention.BondBasis)
    discount = FlatForward.from_rate(today, 0.06, Actual360())
    helpers = [
        SpreadCdsHelper(
            quote, Period(n, TimeUnit.Years), _SETTLEMENT_DAYS, calendar, Frequency.Quarterly, convention, rule,
            day_counter, _RECOVERY, discount,
        )
        for n, quote in _SPREADS
    ]
    curve = PiecewiseDefaultCurve(traits, today, helpers, day_counter, interpolator=interpolator)
    protection_start = today + _SETTLEMENT_DAYS

    def fair_spread(anchor: Date, n: int, quote: float) -> float:
        schedule = _schedule(
            calendar.adjust(protection_start, convention), anchor + Period(n, TimeUnit.Years), convention, rule
        )
        cds = CreditDefaultSwap(
            ProtectionSide.Buyer, 1.0, quote, schedule, convention, day_counter, True, True, protection_start
        )
        cds.set_pricing_engine(MidPointCdsEngine(curve, _RECOVERY, discount))
        return cds.fair_spread()

    with SavedSettings():
        ObservableSettings().include_todays_cash_flows = True
        yield fair_spread


def _check_spreads(traits: type, interpolator: Any) -> None:
    today = ObservableSettings().evaluation_date_or_today()
    with _spread_pricer(traits, interpolator) as fair_spread:
        for n, quote in _SPREADS:
            assert abs(fair_spread(today, n, quote) - quote) <= _TOLERANCE, n


def _check_roll_spreads(
    today: Date, name: str, expected: list[float], fair_spread: Callable[[Date, int, float], float]
) -> int:
    # v1.44.1 defaultprobabilitycurves.cpp:203-208 adds the tenor to today.
    # defaultprobabilityhelpers.cpp:92-93 adds it to protection start, one day later.
    mismatches = 0
    for (n, quote), original_cpp, matched_cpp in zip(_SPREADS, expected[::2], expected[1::2], strict=True):
        original = fair_spread(today, n, quote)
        matched = fair_spread(today + _SETTLEMENT_DAYS, n, quote)
        label = f"{today} {name} {n}Y"
        tolerance.tight(original, original_cpp, reason=f"{label} evaluation date")
        tolerance.tight(matched, matched_cpp, reason=f"{label} protection start")
        assert abs(matched - quote) <= _TOLERANCE, label
        if today.day_of_month() == 20:
            mismatches += abs(original - quote) > 1.0e-6
        else:
            assert abs(original - quote) <= _TOLERANCE, label
    return mismatches


def test_cds_roll_dates() -> None:
    curves = {
        "flatHazard": (HazardRate, BackwardFlatInterpolation),
        "flatDensity": (DefaultDensity, BackwardFlatInterpolation),
        "linearDensity": (DefaultDensity, LinearInterpolation),
        "logLinearSurvival": (SurvivalProbability, LogLinearInterpolation),
    }
    dates = [
        Date.from_ymd(day, month, year)
        for year in (2026, 2027)
        for month in (Month.March, Month.June, Month.September, Month.December)
        for day in (19, 20, 21)
    ]
    cases = load("java/termstructures/credit/cds/roll/dates")["cases"]
    mismatches = 0
    with SavedSettings():
        for today, case in zip(dates, cases, strict=True):
            assert case["inputs"] == {
                "evaluationDate": today.serial_number(),
                "anchors": ["evaluationDate", "protectionStart"],
                "years": [n for n, _ in _SPREADS],
            }
            ObservableSettings().evaluation_date = today
            for name, (traits, interpolator) in curves.items():
                expected = case["expected"][name]
                with _spread_pricer(traits, interpolator) as fair_spread:
                    mismatches += _check_roll_spreads(today, name, expected, fair_spread)
    assert mismatches == 116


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
        assert abs(cds.fair_upfront() - quote) <= _TOLERANCE, n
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
