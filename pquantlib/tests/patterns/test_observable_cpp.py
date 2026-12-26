"""The tests of C++'s test-suite/observable.cpp (v1.44.1) that need more than an observer and a quote."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICPXT
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.inflation.inflation_helpers import ZeroCouponInflationSwapHelper
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import (
    StrippedOptionletAdapter,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.fixture(autouse=True)
def _updates_enabled_again() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    ObservableSettings().enable_updates()


def test_deep_update() -> None:
    """# C++ parity: test-suite/observable.cpp, testDeepUpdate."""
    settings = ObservableSettings()
    today = settings.evaluation_date_or_today()
    settings.disable_updates(deferred=True)
    curve = FlatForward.from_rate(None, 0.02, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())
    quote = SimpleQuote(0.20)
    volatility = StrippedOptionletAdapter(
        StrippedOptionlet(
            settlement_days=0,
            calendar=NullCalendar(),
            business_day_convention=BusinessDayConvention.Unadjusted,
            ibor_index=Euribor(Period(3, TimeUnit.Months), curve),
            optionlet_dates=[today + 90, today + 180],
            strikes=[0.01, 0.02],
            optionlet_volatilities=[[quote, quote], [quote, quote]],
            day_counter=Actual365Fixed(),
        )
    )

    def at() -> float:
        return volatility.volatility(today + 100, 0.01)

    tolerance.tight(at(), 0.20)
    quote.set_value(0.21)
    tolerance.tight(at(), 0.20)
    volatility.update()
    tolerance.tight(at(), 0.20)
    volatility.deep_update()
    tolerance.tight(at(), 0.21)


class _Setup:
    def __init__(self, rng: MersenneTwisterUniformRng) -> None:
        self.rng = rng
        self.observable = Observable()
        self.expected: list[_Observer] = []
        self.additional: list[_Observer] = []


class _Observer:
    def __init__(self, setup: _Setup | None = None) -> None:
        self._setup = setup
        self.updates = 0

    def update(self) -> None:
        self.updates += 1
        setup = self._setup
        if setup is None:
            return
        for _ in range(100):
            observer = _Observer()
            setup.observable.register_with(observer)
            setup.additional.append(observer)
        for _ in range(5):
            j = setup.rng.next_int32() % len(setup.expected)
            if setup.expected[j] is not self:
                del setup.expected[j]


def test_add_and_delete_observer_during_notify_observers() -> None:
    """# C++ parity: test-suite/observable.cpp, testAddAndDeleteObserverDuringNotifyObservers."""
    initial = 20
    rng = MersenneTwisterUniformRng(42)
    for _ in range(100):
        setup = _Setup(rng)
        for i in range(initial):
            observer = _Observer(setup if i in (initial // 3, initial // 2) else None)
            setup.observable.register_with(observer)
            setup.expected.append(observer)
        setup.observable.notify_observers()
        assert all(o.updates > 0 for o in setup.expected), "missed observer update detected"


def test_deferred_observer_lifetime() -> None:
    """# C++ parity: test-suite/observable.cpp, testDeferredObserverLifetime."""
    settings = ObservableSettings()
    settings.evaluation_date = Date.from_ymd(24, Month.December, 2025)
    helper = ZeroCouponInflationSwapHelper(
        SimpleQuote(0.02),
        Period(3, TimeUnit.Months),
        Date.from_ymd(29, Month.December, 2026),
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        ActualActual(Convention.ISDA),
        EUHICPXT(),
        InterpolationType.Flat,
    )
    settings.disable_updates(deferred=True)
    settings.evaluation_date = Date.from_ymd(29, Month.December, 2025)
    settings.enable_updates()
    assert helper.swap() is not None


def test_duplicate_registration() -> None:
    """An observer that registers twice is notified once, and unregisters at once.

    # C++ parity: test-suite/observable.cpp, testDuplicateRegistration.
    """

    class UpdateCounter:
        counter = 0

        def update(self) -> None:
            self.counter += 1

    observable = Observable()
    first, second = UpdateCounter(), UpdateCounter()
    assert observable.register_with(first)
    assert not observable.register_with(first)
    observable.register_with(second)

    observable.notify_observers()
    assert (first.counter, second.counter) == (1, 1)

    assert observable.unregister_with(first) == 1
    observable.notify_observers()
    assert (first.counter, second.counter) == (1, 2)

    assert observable.register_with(first)
    observable.notify_observers()
    assert (first.counter, second.counter) == (2, 3)
