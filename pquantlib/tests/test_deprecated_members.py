"""Classes, constructors and functions that C++ marks as deprecated, against C++.

Reference: ``migration-harness/cpp/probes/java/library/deprecated_members_probe.cpp``.
"""

# pyright: reportDeprecated=false

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.range_accrual import RangeAccrualFloatersCoupon, RangeAccrualLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.tonar import Tona, Tonar
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.log_interpolation import DefaultLogCubic, DefaultLogMixedLinearCubic
from pquantlib.math.interpolations.mixed_interpolation import MixedInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.vanilla.black_delta_calculator import (
    BlackDeltaCalculator,
    BlackDeltaPremiumAdjustedMaxStrikeClass,
    BlackDeltaPremiumAdjustedSolverClass,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import DeltaType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.forward_structure import ForwardRateStructure
from pquantlib.termstructures.yield_.piecewise_forward_spreaded_term_structure import (
    PiecewiseForwardSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.piecewise_zero_spreaded_term_structure import (
    PiecewiseZeroSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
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
from tests.outcomes import check, outcome

_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/library/deprecated/members")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


def test_log_cubic_interpolation() -> None:
    inputs = _CASES["log-cubic interpolation"]["inputs"]
    x, y = np.array(inputs["x"]), np.array(inputs["y"])

    def values(f: Interpolation) -> list[list[float]]:
        return [[f(t), f.derivative(t), f.second_derivative(t)] for t in inputs["at"]]

    check(
        {
            "DefaultLogCubic": values(DefaultLogCubic().interpolate(x, y)),
            "DefaultLogMixedLinearCubic": values(DefaultLogMixedLinearCubic(2).interpolate(x, y)),
            "split": values(DefaultLogMixedLinearCubic(3, MixedInterpolation.Behavior.SplitRanges).interpolate(x, y)),
        },
        _CASES["log-cubic interpolation"]["expected"],
    )


def test_black_deltas() -> None:
    found: list[object] = []
    for option_type in (OptionType.Call, OptionType.Put):
        for std_dev in (0.0, 0.2):
            market = (option_type, DeltaType.PaSpot, 1.3, 0.98, 0.95, std_dev)
            c = BlackDeltaCalculator(*market)
            solver = BlackDeltaPremiumAdjustedSolverClass(*market, 0.25)
            most = BlackDeltaPremiumAdjustedMaxStrikeClass(*market)
            found += [
                outcome(lambda k=k, c=c, s=solver, m=most: [c.cum_d1(k), c.cum_d2(k), c.n_d1(k), c.n_d2(k), s(k), m(k)])
                for k in _CASES["Black deltas"]["inputs"]["strikes"]
            ]
    check(found, _CASES["Black deltas"]["expected"])


def test_forward_rate_structure() -> None:
    class Forwards(ForwardRateStructure):
        def max_date(self) -> Date:
            return Date.max_date()

        def _forward_impl(self, t: float) -> float:
            return 0.02 + 0.01 * t - 0.001 * t * t

    curves = {
        "fixed": Forwards(reference_date=_TODAY, calendar=TARGET(), day_counter=Actual365Fixed()),
        "moving": Forwards(settlement_days=2, calendar=TARGET(), day_counter=Actual360()),
        "jumped": Forwards(
            reference_date=_TODAY,
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            jumps=[SimpleQuote(0.99)],
            jump_dates=[_TODAY + 200],
        ),
    }
    continuous = Compounding.Continuous
    found = {
        name: {
            "reference": c.reference_date().serial_number(),
            "values": [
                [c.discount(t), c.zero_rate(t, continuous).rate(), c.forward_rate(t, t, continuous).rate()]
                for t in _CASES["forward-rate structure"]["inputs"]["times"]
            ],
        }
        for name, c in curves.items()
    }
    check(found, _CASES["forward-rate structure"]["expected"])


def _spreaded() -> list[YieldTermStructure]:
    base = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    spreads = [SimpleQuote(0.001), SimpleQuote(0.004)]
    dates = [_TODAY + 100, _TODAY + 900]
    compounding, frequency = Compounding.Compounded, Frequency.Semiannual
    return [
        ZeroSpreadedTermStructure(base, SimpleQuote(0.002), compounding, frequency, Actual360()),
        PiecewiseZeroSpreadedTermStructure(base, spreads, dates, compounding, frequency, day_counter=Actual360()),
        PiecewiseForwardSpreadedTermStructure(base, spreads, dates, day_counter=Actual360()),
    ]


def test_day_counter_of_spreaded_curves() -> None:
    found = [
        {
            "day counter": c.day_counter().name(),
            "discounts": [c.discount(0.2), c.discount(1.0), c.discount(_TODAY + 800)],
        }
        for c in _spreaded()
    ]
    check(found, _CASES["spreaded curves"]["expected"])


def test_forward_rate_over_a_period() -> None:
    """Not deprecated: the overload of ``forwardRate`` that takes a period."""
    curve = _spreaded()[2]

    def rate(d: Date, p: Period, dc: DayCounter, c: Compounding, f: Frequency, extrapolate: bool = False) -> object:
        def calculate() -> list[object]:
            r = curve.forward_rate(d, p, c, f, extrapolate, dc)
            return [r.rate(), r.day_counter().name()]

        return outcome(calculate)

    days, months, annual, continuous = TimeUnit.Days, TimeUnit.Months, Frequency.Annual, Compounding.Continuous
    check(
        {
            "month": rate(
                Date.from_ymd(30, Month.December, 2015), Period(2, months), Actual360(), Compounding.Simple, annual
            ),
            "days": rate(
                _TODAY + 10, Period(45, days), Actual365Fixed(), Compounding.Compounded, Frequency.Quarterly
            ),
            "nothing": rate(_TODAY + 10, Period(0, days), Actual360(), continuous, annual),
            "backwards": rate(_TODAY + 40, Period(-10, days), Actual360(), continuous, annual),
            "beyond": rate(_TODAY + 890, Period(1, months), Actual360(), continuous, annual),
            "extrapolated": rate(_TODAY + 890, Period(1, months), Actual360(), continuous, annual, True),
        },
        _CASES["forward rate over a period"]["expected"],
    )


def test_range_accrual() -> None:
    """The older name of the observation schedule, and legs without a payment day counter."""
    inputs = _CASES["range accrual"]["inputs"]
    start, end = Date(inputs["start"]), Date(inputs["end"])
    index = Euribor.six_months(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    following = BusinessDayConvention.Following

    def schedule(last: Date, tenor: int) -> Schedule:
        return Schedule.from_rule(
            start, last, Period(tenor, TimeUnit.Months), TARGET(), following, following, DateGeneration.Forward, False
        )

    coupon = RangeAccrualFloatersCoupon(
        end, 100.0, index, start, end, 2, Actual360(), 1.0, 0.0, None, None, schedule(end, 1), 0.01, 0.05
    )

    def leg(gearing: float) -> object:
        def calculate() -> list[object]:
            coupons = (
                RangeAccrualLeg(schedule(end + Period(6, TimeUnit.Months), 6), index)
                .with_notionals(100.0)
                .with_gearings(gearing)
                .with_spreads(0.01)
                .with_lower_triggers(0.01)
                .with_upper_triggers(0.05)
                .with_observation_tenor(Period(1, TimeUnit.Months))
                .build()
            )
            return [[c.day_counter().name(), c.accrual_period()] for c in coupons if isinstance(c, Coupon)]

        return outcome(calculate)

    check(
        {
            "observations": [d.serial_number() for d in coupon.observations_schedule().dates],
            "leg": leg(1.0),
            "fixed leg": leg(0.0),
        },
        _CASES["range accrual"]["expected"],
    )


def test_tona() -> None:
    assert Tona is Tonar
    tona = Tona()
    check(
        {
            "name": tona.name(),
            "calendar": tona.fixing_calendar().name(),
            "day counter": tona.day_counter().name(),
        },
        _CASES["Tona"]["expected"],
    )
