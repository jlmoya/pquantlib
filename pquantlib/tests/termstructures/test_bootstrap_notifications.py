"""How often a bootstrapped curve and the curves of a ``MultiCurve`` notify, against C++.

Both observe what their helpers and their members observe, not the helpers and the members themselves. Reference:
``migration-harness/cpp/probes/java/termstructures/bootstrap_notifications_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.convex_monotone_interpolation import ConvexMonotone
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap.local_bootstrap import LocalBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper, UpfrontCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.multi_curve import MultiCurve
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

type _Changes = dict[str, Callable[[], object]]

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/termstructures/bootstrap/notifications")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_END = Date.from_ymd(16, Month.September, 2019)
_FIXING_DATE = Date.from_ymd(9, Month.September, 2015)
_FOLLOWING, _UNADJUSTED = BusinessDayConvention.Following, BusinessDayConvention.Unadjusted
_THIRTY360 = Thirty360(Convention.BondBasis)


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


def _move(quote: SimpleQuote) -> Callable[[], object]:
    return lambda: quote.set_value(quote.value() * 1.01)


def _set_date(d: Date) -> None:
    ObservableSettings().evaluation_date = d


def _notified(curve: Any, use: Callable[[], object], changes: _Changes) -> dict[str, list[int]]:
    """For each change: the notifications of a curve that was used before it, and of one that forwards all of them."""
    result: dict[str, list[int]] = {}
    for name, change in changes.items():
        counts: list[int] = []
        for forward in (curve.forward_first_notification_only, curve.always_forward_notifications):
            _set_date(_TODAY)
            forward()
            use()
            counter = _Counter()
            curve.register_with(counter)
            change()
            counts.append(counter.count)
            curve.unregister_with(counter)
        result[name] = counts
    return result


class _Market:
    def __init__(self) -> None:
        self.deposit, self.first, self.second = SimpleQuote(0.01), SimpleQuote(0.02), SimpleQuote(0.025)
        self.extra, self.rate = SimpleQuote(0.03), SimpleQuote(0.015)
        self.discount = FlatForward(_TODAY, self.rate, Actual365Fixed())
        self.index = Euribor(Period(6, TimeUnit.Months))
        self.helpers: list[BootstrapHelper[Any]] = [
            DepositRateHelper(self.deposit, ibor_index=self.index),
            self.swap(self.first, 2),
            self.swap(self.second, 5),
        ]

    def swap(self, quote: SimpleQuote, years: int) -> SwapRateHelper:
        return SwapRateHelper(
            quote, Period(years, TimeUnit.Years), TARGET(), Frequency.Annual, _UNADJUSTED, _THIRTY360, self.index,
            discount_curve=self.discount,
        )  # fmt: skip

    def changes(self) -> _Changes:
        helper = self.helpers[2]
        return {
            "deposit": _move(self.deposit),
            "swap": _move(self.second),
            "additional helper": _move(self.extra),
            "discount": _move(self.rate),
            "fixing": lambda: self.index.add_fixing(_FIXING_DATE, 0.01, True),
            "evaluation date": lambda: _set_date(_TODAY + 1),
            "helper updates": helper.update,
            "helper notifies": helper.notify_observers,
        }


def _yield_curve(name: str, market: _Market) -> PiecewiseYieldCurve:
    dc = Actual365Fixed()
    if name == "iterative, moving":
        return PiecewiseYieldCurve(Discount, None, market.helpers, dc, TARGET(), settlement_days=0)
    if name == "local":
        return PiecewiseYieldCurve(
            ForwardRate, _TODAY, market.helpers, dc, interpolator=ConvexMonotone(), bootstrap=LocalBootstrap
        )
    bootstrap = (
        GlobalBootstrap(Discount, 1.0e-10, additional_helpers=[market.swap(market.extra, 3)])
        if name == "global"
        else None
    )
    return PiecewiseYieldCurve(Discount, _TODAY, market.helpers, dc, bootstrap=bootstrap)


@pytest.mark.parametrize("name", ["iterative", "iterative, moving", "local", "global"])
def test_yield_curve(name: str) -> None:
    _set_date(_TODAY)
    market = _Market()
    curve = _yield_curve(name, market)
    assert _notified(curve, lambda: curve.discount(_END), market.changes()) == _CASES[name]


def test_default_curve() -> None:
    _set_date(_TODAY)
    first, second, rate = SimpleQuote(0.01), SimpleQuote(0.015), SimpleQuote(0.02)
    discount = FlatForward(_TODAY, rate, Actual365Fixed())
    helpers = [
        SpreadCdsHelper(
            quote, Period(years, TimeUnit.Years), 0, TARGET(), Frequency.Quarterly, _FOLLOWING,
            DateGeneration.TwentiethIMM, Actual360(), 0.4, discount,
        )
        for quote, years in ((first, 2), (second, 5))
    ]  # fmt: skip
    curve = PiecewiseDefaultCurve(
        HazardRate, _TODAY, helpers, Actual365Fixed(), interpolator=BackwardFlatInterpolation
    )
    changes: _Changes = {
        "quote": _move(second),
        "discount": _move(rate),
        "evaluation date": lambda: _set_date(_TODAY + 1),
        "helper updates": helpers[1].update,
        "helper notifies": helpers[1].notify_observers,
    }
    assert _notified(curve, lambda: curve.survival_probability(_END), changes) == _CASES["default"]


def test_zero_inflation_curve() -> None:
    _set_date(_TODAY)
    first, second = SimpleQuote(0.01), SimpleQuote(0.015)
    index = EUHICP()
    base, july = Date.from_ymd(1, Month.June, 2015), Date.from_ymd(1, Month.July, 2015)
    index.add_fixing(base, 100.0)
    index.add_fixing(july, 100.1)
    helpers = [
        ZeroCouponInflationSwapHelper(
            quote, Period(3, TimeUnit.Months), _TODAY + Period(years, TimeUnit.Years), TARGET(), _FOLLOWING,
            Actual365Fixed(), index, InterpolationType.Flat,
        )
        for quote, years in ((first, 2), (second, 5))
    ]  # fmt: skip
    curve = PiecewiseZeroInflationCurve(_TODAY, base, Frequency.Monthly, Actual365Fixed(), helpers)
    changes: _Changes = {
        "quote": _move(second),
        "fixing": lambda: index.add_fixing(july, 100.1, True),
        "helper updates": helpers[1].update,
        "helper notifies": helpers[1].notify_observers,
    }
    use = lambda: curve.zero_rate(Date.from_ymd(1, Month.June, 2018))  # noqa: E731
    assert _notified(curve, use, changes) == _CASES["zero inflation"]


def test_multi_curve() -> None:
    _set_date(_TODAY)
    to_forwarding, to_discount = RelinkableYieldTermStructure(), RelinkableYieldTermStructure()
    index = Euribor(Period(6, TimeUnit.Months), to_forwarding)
    first, second, spread = SimpleQuote(0.02), SimpleQuote(0.025), SimpleQuote(-0.01)
    helpers = [
        SwapRateHelper(
            quote, Period(years, TimeUnit.Years), TARGET(), Frequency.Annual, _UNADJUSTED, _THIRTY360, index,
            discount_curve=to_discount,
        )
        for quote, years in ((first, 2), (second, 5))
    ]  # fmt: skip
    forwarding = PiecewiseYieldCurve(
        Discount, _TODAY, helpers, Actual365Fixed(), bootstrap=GlobalBootstrap(Discount, 1.0e-10)
    )
    curves = MultiCurve(1.0e-10)
    counters = [_Counter() for _ in range(4)]
    observed: list[YieldTermStructure] = [forwarding, to_forwarding, to_discount]
    for subject, i in zip(observed, (0, 2, 3), strict=True):
        subject.register_with(counters[i])
    steps: dict[str, list[int]] = {}

    def step(name: str, change: Callable[[], object], solved: bool = True) -> None:
        if solved:
            _set_date(_TODAY)
            forwarding.discount(_END)
            to_discount.discount(_END)
        for c in counters:
            c.count = 0
        change()
        steps[name] = [c.count for c in counters]

    step("add the bootstrapped curve", lambda: curves.add_bootstrapped_curve(to_forwarding, forwarding), False)
    discount = ZeroSpreadedTermStructure(to_forwarding, spread)
    discount.register_with(counters[1])
    step("add the other curve", lambda: curves.add_non_bootstrapped_curve(to_discount, discount), False)
    step("quote", _move(first))
    step("quote again", _move(first), False)
    step("spread", _move(spread))
    step("evaluation date", lambda: _set_date(_TODAY + 1))
    step("update", curves.update)
    step("update again", curves.update, False)
    step("forwarding curve updates", forwarding.update)
    step("discount curve updates", discount.update)
    forwarding.always_forward_notifications()
    step("quote, all forwarded", _move(second))
    step("spread, all forwarded", _move(spread))
    step("fixing, all forwarded", lambda: index.add_fixing(_FIXING_DATE, 0.01, True))
    step("evaluation date, all forwarded", lambda: _set_date(_TODAY + 1))
    assert steps == _CASES["multi curve"]


@pytest.mark.parametrize("name", ["FRA", "OIS", "spread CDS", "upfront CDS", "zero coupon", "year on year"])
def test_rejected_helper_detaches_from_its_quote(name: str) -> None:
    _set_date(_TODAY)
    rate = SimpleQuote(0.02)
    curve = FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed())
    month = Period(1, TimeUnit.Months)
    lag = Period(3, TimeUnit.Months)
    custom = PillarChoice.CustomDate
    cds = (month, 0, TARGET(), Frequency.Quarterly, _FOLLOWING, DateGeneration.CDS2015, Actual360(), 0.4, curve)
    helpers: dict[str, Callable[[], object]] = {
        "FRA": lambda: FraRateHelper(rate, 3, ibor_index=Euribor6M(), pillar=custom, custom_pillar_date=_TODAY),
        "OIS": lambda: OISRateHelper(
            2, Period(5, TimeUnit.Years), rate, Eonia(), payment_calendar=TARGET(),
            pillar=custom, custom_pillar_date=_TODAY,
        ),
        "spread CDS": lambda: SpreadCdsHelper(rate, *cds),
        "upfront CDS": lambda: UpfrontCdsHelper(rate, 0.01, *cds),
        "zero coupon": lambda: ZeroCouponInflationSwapHelper(
            rate, lag, _END, TARGET(), _FOLLOWING, Actual360(), EUHICP(), InterpolationType.Linear, custom, _TODAY
        ),
        "year on year": lambda: YearOnYearInflationSwapHelper(
            rate, lag, _END, TARGET(), _FOLLOWING, Actual360(), YYEUHICP(), InterpolationType.Linear, curve,
            custom, _TODAY,
        ),
    }
    # The exception keeps the constructor frame alive during both notifications.
    with pytest.raises(LibraryException) as refused:
        helpers[name]()
    _set_date(_TODAY + 1)
    _move(rate)()
    assert (refused.value is not None) is _CASES[name]["refused"]
    assert bool(rate.observers()) is _CASES[name]["retained"]
