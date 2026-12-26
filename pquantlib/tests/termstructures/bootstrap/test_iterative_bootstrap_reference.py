"""Yield curves from IterativeBootstrap against C++.

The arguments of the bootstrap, helpers that are expired, invalid or in the way of each other, solutions that start from
the previous one, moving evaluation dates, and negative rates for each kind of curve. Reference:
``migration-harness/cpp/probes/java/termstructures/yield/iterative_bootstrap_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.cubic_interpolation import Cubic, DerivativeApprox
from pquantlib.math.interpolations.linear import Linear
from pquantlib.math.interpolations.log_interpolation import LogLinear, MonotonicLogCubic
from pquantlib.math.interpolations.mixed_interpolation import MixedInterpolation, MixedLinearCubic
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap.iterative_bootstrap import IterativeBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.fx_swap_rate_helper import FxSwapRateHelper
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, SimpleZeroYield, ZeroYield
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, list[dict[str, Any]]] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/iterative/bootstrap")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_NORMAL = (0.010, 0.012, 0.015, 0.018, 0.021, 0.024, 0.028, 0.032)
_HIGHER = (0.011, 0.014, 0.018, 0.022, 0.026, 0.029, 0.033, 0.036)
_NEGATIVE = (-0.006, -0.0055, -0.005, -0.004, -0.003, -0.002, 0.001, 0.005)
_HUGE = (0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35)

type Helper = BootstrapHelper[Any]


def _euribor(months: int) -> Euribor:
    return Euribor(Period(months, TimeUnit.Months))


class _Market:
    """Quotes of deposits over 1, 3 and 6 months and of swaps over 1, 2, 3, 5 and 10 years."""

    def __init__(self, *rates: float) -> None:
        self.quotes = [SimpleQuote(rate) for rate in rates]
        index = _euribor(6)
        self.helpers: list[Helper] = []
        for i, (quote, tenor) in enumerate(zip(self.quotes, (1, 3, 6, 1, 2, 3, 5, 10), strict=False)):
            self.helpers.append(
                DepositRateHelper(
                    quote,
                    Period(tenor, TimeUnit.Months),
                    2,
                    TARGET(),
                    BusinessDayConvention.ModifiedFollowing,
                    True,
                    Actual360(),
                )
                if i < 3
                else SwapRateHelper(
                    quote,
                    Period(tenor, TimeUnit.Years),
                    TARGET(),
                    Frequency.Annual,
                    BusinessDayConvention.Unadjusted,
                    Thirty360(Convention.BondBasis),
                    index,
                )
            )

    def set(self, rates: Sequence[float]) -> None:
        for quote, rate in zip(self.quotes, rates, strict=True):
            quote.set_value(rate)


def _expired(day: int) -> Helper:
    return DepositRateHelper(0.02, ibor_index=_euribor(3), fixing_date=Date.from_ymd(day, Month.June, 2015))


def _curve(helpers: Sequence[Helper], traits: type = Discount, interpolator: Any = None, **arguments: Any) -> PiecewiseYieldCurve:
    return PiecewiseYieldCurve(
        traits,
        _TODAY,
        helpers,
        Actual365Fixed(),
        interpolator=interpolator or LogLinear(),
        bootstrap=partial(IterativeBootstrap, **arguments),
    )


def _compare(expected: dict[str, Any], make: Callable[[], PiecewiseYieldCurve]) -> PiecewiseYieldCurve | None:
    """The nodes of the curve, or the error."""
    if "throws" in expected:
        with pytest.raises(LibraryException) as refused:
            make().dates()
        assert str(refused.value) == expected["throws"]
        return None
    curve = make()
    assert [d.serial for d in curve.dates()] == expected["dates"]
    for i, (actual, cpp) in enumerate(zip(curve.data(), expected["data"], strict=True)):
        tolerance.tight(actual, cpp, reason=f"node {i}")
    assert curve.max_date().serial == expected["maxDate"]
    return curve


_ARGUMENTS: dict[str, dict[str, Any]] = {
    "none": {},
    "accuracy": {"accuracy": 1e-4},
    "bounds": {"min_value": 0.5, "max_value": 1.1},
    "bounds_too_narrow": {"min_value": 0.99, "max_value": 1.0},
    "bounds_extended": {"min_value": 0.99, "max_value": 1.0, "max_attempts": 5, "max_factor": 1.5, "min_factor": 1.2},
    "bounds_fallback": {
        "min_value": 0.98,
        "max_value": 1.0,
        "max_attempts": 2,
        "max_factor": 1.1,
        "min_factor": 1.05,
        "dont_throw": True,
        "dont_throw_steps": 7,
    },
    "few_evaluations": {"max_evaluations": 4},
    "few_evaluations_fallback": {"max_evaluations": 4, "dont_throw": True},
    "max_factor": {"max_attempts": 2, "max_factor": 0.5},
    "min_factor": {"max_attempts": 2, "min_factor": 0.5},
}


@pytest.mark.parametrize("name", _ARGUMENTS)
def test_arguments_match_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = _CASES[f"arguments_{name}"]
    market = _Market(*_NORMAL)
    curve = _compare(expected[0], lambda: _curve(market.helpers, **_ARGUMENTS[name]))
    if len(expected) > 1:
        market.set(_HIGHER)
        _compare(expected[1], lambda: curve or _curve(market.helpers, **_ARGUMENTS[name]))


def _fra(months: int, pillar: Date | None = None) -> Helper:
    choice = PillarChoice.LastRelevantDate if pillar is None else PillarChoice.CustomDate
    return FraRateHelper(0.02, months, ibor_index=_euribor(6), pillar=choice, custom_pillar_date=pillar)


def _with_helpers(name: str) -> PiecewiseYieldCurve:
    market = _Market(*_NORMAL)
    helpers = market.helpers
    match name:
        case "none":
            helpers.clear()
        case "expired":
            helpers += [_expired(8), _expired(9)]
        case "all_expired":
            helpers = [_expired(8), _expired(9)]
        case "too_few":
            mixed = MixedLinearCubic(1, MixedInterpolation.Behavior.ShareRanges, DerivativeApprox.Spline)
            return _curve([_Market(0.01).helpers[0], _expired(8)], ZeroYield, mixed)
        case "same_pillar":
            helpers.append(_Market(0.01, 0.012).helpers[1])
        case "unsorted":
            helpers[0], helpers[6] = helpers[6], helpers[0]
            helpers[2], helpers[3] = helpers[3], helpers[2]
        case "invalid_quote":
            market.quotes[4].reset()
        case "does_not_extend":
            helpers[3] = _fra(3, Date.from_ymd(18, Month.February, 2016))
        case "pillar_before_the_end":
            helpers = [*helpers[:3], _fra(6, Date.from_ymd(1, Month.September, 2016)), _fra(12)]
        case _:
            raise ValueError(name)
    return _curve(helpers)


@pytest.mark.parametrize("name", [n.removeprefix("helpers_") for n in _CASES if n.startswith("helpers_")])
def test_helpers_match_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    _compare(_CASES[f"helpers_{name}"][0], lambda: _with_helpers(name))


@pytest.mark.parametrize("moving", [True, False])
def test_the_evaluation_date_moves(moving: bool) -> None:
    ObservableSettings().evaluation_date = _TODAY
    market = _Market(*_NORMAL)
    curve = (
        PiecewiseYieldCurve(
            Discount, None, market.helpers, Actual365Fixed(), TARGET(), interpolator=LogLinear(), settlement_days=0
        )
        if moving
        else _curve(market.helpers)
    )
    for days, expected in zip(
        (0, 1, 40, -7), _CASES["date_moving_curve" if moving else "date_fixed_curve"], strict=True
    ):
        ObservableSettings().evaluation_date = _TODAY + days
        _compare(expected, lambda: curve)


_KINDS: dict[str, tuple[type, Any]] = {
    "discount_loglinear": (Discount, LogLinear()),
    "discount_linear": (Discount, Linear()),
    "discount_logcubic": (Discount, MonotonicLogCubic()),
    "zero_linear": (ZeroYield, Linear()),
    "zero_loglinear": (ZeroYield, LogLinear()),
    "zero_cubic": (ZeroYield, Cubic()),
    "forward_flat": (ForwardRate, BackwardFlat()),
    "forward_linear": (ForwardRate, Linear()),
    "forward_loglinear": (ForwardRate, LogLinear()),
    "simple_linear": (SimpleZeroYield, Linear()),
}


@pytest.mark.parametrize("name", _KINDS)
def test_rates_match_cpp(name: str) -> None:
    """Normal, higher, huge and negative rates, each time from the last solution, and negative rates from scratch."""
    ObservableSettings().evaluation_date = _TODAY
    traits, interpolator = _KINDS[name]
    market = _Market(*_NORMAL)
    curve = _curve(market.helpers, traits, interpolator)
    expected = _CASES[f"rates_{name}"]
    for rates, step in zip((_NORMAL, _HIGHER, _HUGE, _NORMAL, _NEGATIVE), expected[:-1], strict=True):
        market.set(rates)
        _compare(step, lambda: curve)
    _compare(expected[-1], lambda: _curve(_Market(*_NEGATIVE).helpers, traits, interpolator))


def test_every_case_is_compared() -> None:
    names = {f"arguments_{n}" for n in _ARGUMENTS} | {f"rates_{n}" for n in _KINDS}
    names |= {"date_moving_curve", "date_fixed_curve"} | {n for n in _CASES if n.startswith("helpers_")}
    assert names == set(_CASES)


def test_large_rates() -> None:
    """Deposits at rates of up to 240%.

    # C++ parity: test-suite/piecewiseyieldcurve.cpp, testLargeRates.
    """
    today = Date.from_ymd(12, Month.October, 2017)
    ObservableSettings().evaluation_date = today
    helpers = [
        DepositRateHelper(rate, tenor, 0, WeekendsOnly(), BusinessDayConvention.Following, False, Actual360())
        for rate, tenor in (
            (2.418633, Period(1, TimeUnit.Weeks)),
            (1.361540, Period(2, TimeUnit.Weeks)),
            (1.195362, Period(3, TimeUnit.Weeks)),
            (0.829009, Period(1, TimeUnit.Months)),
        )
    ]
    curve = PiecewiseYieldCurve(
        ForwardRate,
        today,
        helpers,
        Actual360(),
        interpolator=BackwardFlat(),
        bootstrap=partial(IterativeBootstrap, max_value=3.0),
    )
    assert 0.9 < curve.discount(0.01) < 1.0

    # the bounds C++ uses by default are too narrow
    refused = PiecewiseYieldCurve(ForwardRate, today, helpers, Actual360(), interpolator=BackwardFlat())
    with pytest.raises(LibraryException, match="root not bracketed"):
        refused.discount(0.01)


def test_iterative_bootstrap_retries() -> None:
    """An ARS curve with USD as collateral on 25 September 2019, which needs wider bounds than the first ones.

    # C++ parity: test-suite/piecewiseyieldcurve.cpp, testIterativeBootstrapRetries.
    """
    asof = Date.from_ymd(25, Month.September, 2019)
    ObservableSettings().evaluation_date = asof
    day_counter = Actual365Fixed()
    usd_nodes = [
        ((25, 9, 2019), 1.000000000),
        ((26, 9, 2019), 0.999940837),
        ((8, 10, 2019), 0.999309357),
        ((16, 10, 2019), 0.998894646),
        ((22, 10, 2019), 0.998574816),
        ((30, 10, 2019), 0.998162528),
        ((2, 12, 2019), 0.996552511),
        ((31, 12, 2019), 0.995197584),
        ((29, 1, 2020), 0.993915264),
        ((2, 3, 2020), 0.992530008),
        ((31, 3, 2020), 0.991329696),
        ((29, 4, 2020), 0.990179606),
        ((29, 5, 2020), 0.989005698),
        ((1, 7, 2020), 0.987751691),
        ((29, 7, 2020), 0.986703371),
        ((31, 8, 2020), 0.985495036),
        ((30, 9, 2020), 0.984413446),
    ]
    usd = InterpolatedDiscountCurve(
        [Date.from_ymd(d, Month(m), y) for (d, m, y), _ in usd_nodes], [v for _, v in usd_nodes], day_counter
    )
    spot = SimpleQuote(56.881)
    points = {
        Period(1, TimeUnit.Months): 8.5157,
        Period(2, TimeUnit.Months): 12.7180,
        Period(3, TimeUnit.Months): 17.8310,
        Period(6, TimeUnit.Months): 30.3680,
        Period(9, TimeUnit.Months): 45.5520,
        Period(1, TimeUnit.Years): 60.7370,
    }
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
    following = BusinessDayConvention.Following
    helpers = [
        FxSwapRateHelper(p, spot, tenor, 2, calendar, following, False, True, usd) for tenor, p in points.items()
    ]
    start = calendar.advance(calendar.adjust(asof), 2, TimeUnit.Days)
    dated = [
        FxSwapRateHelper.from_dates(p, spot, start, calendar.advance_period(start, tenor), True, usd)
        for tenor, p in points.items()
    ]

    def curve(helpers: Sequence[Helper], **arguments: Any) -> PiecewiseYieldCurve:
        return PiecewiseYieldCurve(
            Discount,
            asof,
            helpers,
            day_counter,
            interpolator=LogLinear(),
            bootstrap=partial(IterativeBootstrap, **arguments),
        )

    spot_date = Date.from_ymd(27, Month.September, 2019)
    refused = curve(helpers)
    with pytest.raises(LibraryException, match="1st iteration: failed at 1st alive instrument"):
        refused.discount(spot_date)

    ars = curve(helpers, max_attempts=5)
    one_year = Date.from_ymd(28, Month.September, 2020)
    forward = (
        ars.discount(spot_date) * spot.value() / ars.discount(one_year)
        / (usd.discount(spot_date) / usd.discount(one_year))
    )  # fmt: skip
    tolerance.custom(
        forward, spot.value() + 60.7370, abs_tol=1e-10, rel_tol=0.0, reason="the tolerance of C++'s test"
    )

    of_dates = curve(dated, max_attempts=5)
    assert ars.dates() == of_dates.dates()
    for date in ars.dates():
        tolerance.tight(ars.discount(date), of_dates.discount(date))
