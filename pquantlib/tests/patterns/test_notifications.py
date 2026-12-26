"""Who is told of a change, and how often; the expected numbers are from the C++ observers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Final

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.commodities.commodity_curve import CommodityCurve
from pquantlib.experimental.commodities.commodity_type import CommodityType
from pquantlib.experimental.commodities.petroleum_units_of_measure import BarrelUnitOfMeasure
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType
from pquantlib.quotes.eurodollar_futures_quote import EurodollarFuturesImpliedStdDevQuote
from pquantlib.quotes.forward_swap_quote import ForwardSwapQuote
from pquantlib.quotes.implied_std_dev_quote import ImpliedStdDevQuote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_EXPECTED: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load("java/patterns/notifications")["cases"]}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)


class _Counter:
    def __init__(self) -> None:
        self.count = 0

    def update(self) -> None:
        self.count += 1


@pytest.fixture(autouse=True)
def _updates_enabled_again() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    ObservableSettings().enable_updates()


def _changes(subject: Observable, change: Callable[[], object], use: Callable[[], object]) -> list[int]:
    """The number of updates after change, change, use and change, change, use twice and change."""
    counter = _Counter()
    subject.register_with(counter)
    result: list[int] = []
    for uses in (0, 0, 1, 0, 2):
        for _ in range(uses):
            use()
        change()
        result.append(counter.count)
    return result


def test_a_lazy_object_tells_only_what_it_has_to() -> None:
    class _Lazy(LazyObject):
        calculations = 0

        def _perform_calculations(self) -> None:
            self.calculations += 1

    lazy, counter = _Lazy(), _Counter()
    lazy.register_with(counter)
    steps: list[list[int]] = []

    def step(*actions: Callable[[], None]) -> None:
        for action in actions:
            action()
        steps.append([counter.count, lazy.calculations])

    step(lazy.calculate)
    step(lazy.unfreeze)
    step(lazy.freeze, lazy.update)
    step(lazy.calculate)
    step(lazy.unfreeze)
    step(lazy.unfreeze)
    step(lazy.calculate)
    step(lazy.freeze, lazy.recalculate)
    assert steps == _EXPECTED["lazy"]


def test_an_observer_that_registers_twice_is_told_once() -> None:
    quote, twice, once = SimpleQuote(1.0), _Counter(), _Counter()
    steps: list[list[int]] = []

    def step(value: float) -> None:
        quote.set_value(value)
        steps.append([twice.count, once.count])

    for observer in (twice, once, twice):
        quote.register_with(observer)
    step(2.0)
    quote.unregister_with(twice)
    step(3.0)
    quote.unregister_with(twice)  # not there any more
    quote.register_with(twice)
    step(4.0)
    assert steps == _EXPECTED["registered twice"]


def test_an_observer_that_leaves_while_deferred() -> None:
    quote, leaves, stays = SimpleQuote(1.0), _Counter(), _Counter()
    quote.register_with(leaves)
    quote.register_with(stays)
    ObservableSettings().disable_updates(deferred=True)
    quote.set_value(2.0)
    quote.unregister_with(leaves)
    ObservableSettings().enable_updates()
    assert [leaves.count, stays.count] == _EXPECTED["leaves while deferred"]


@pytest.mark.parametrize("name", ["leaves during updates", "leaves during deferred updates"])
def test_an_observer_that_another_one_makes_leave(name: str) -> None:
    quote = SimpleQuote(1.0)

    class _Rival(_Counter):
        def update(self) -> None:
            super().update()
            for rival in rivals:
                if rival is not self:
                    quote.unregister_with(rival)

    rivals = [_Rival(), _Rival()]
    for rival in rivals:
        quote.register_with(rival)
    if "deferred" in name:
        ObservableSettings().disable_updates(deferred=True)
    quote.set_value(2.0)
    ObservableSettings().enable_updates()
    assert sum(rival.count for rival in rivals) == _EXPECTED[name]


def test_two_observers_that_are_equal_are_both_told() -> None:
    quote = SimpleQuote(1.0)
    curves = [
        CommodityCurve(
            "curve", CommodityType("HO", "Heating Oil"), USDCurrency(), BarrelUnitOfMeasure(), NullCalendar(),
            day_counter=Actual365Fixed(),
        )
        for _ in range(2)
    ]
    counters = [_Counter(), _Counter()]
    for curve, counter in zip(curves, counters, strict=True):
        quote.register_with(curve)
        curve.register_with(counter)
    steps: list[Any] = [curves[0] == curves[1]]
    quote.set_value(2.0)
    steps.append([counter.count for counter in counters])
    quote.unregister_with(curves[0])
    quote.set_value(3.0)
    steps.append([counter.count for counter in counters])
    assert steps == _EXPECTED["equal observers"]


@pytest.mark.parametrize("deferred", [False, True])
def test_observers_are_told_in_the_order_of_their_registration(deferred: bool) -> None:
    """In C++ the order is that of the addresses; the port keeps one that does not change from run to run."""
    quote, told = SimpleQuote(1.0), list[int]()

    class _Numbered:
        def __init__(self, number: int) -> None:
            self.number = number

        def update(self) -> None:
            told.append(self.number)

    observers = [_Numbered(i) for i in range(50)]
    for observer in [*observers, observers[0]]:
        quote.register_with(observer)
    if deferred:
        ObservableSettings().disable_updates(deferred=True)
    quote.set_value(2.0)
    ObservableSettings().enable_updates()
    assert told == list(range(50))


def test_flat_curves() -> None:
    ObservableSettings().evaluation_date = _TODAY
    quote = SimpleQuote(0.03)
    curve = FlatForward(_TODAY, quote, Actual365Fixed())
    moving = FlatForward(None, quote, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())

    def change() -> None:
        quote.set_value(quote.value() + 0.001)

    def next_day() -> None:
        ObservableSettings().evaluation_date = ObservableSettings().evaluation_date_or_today() + 1

    assert _changes(curve, change, lambda: curve.discount(1.0)) == _EXPECTED["flat curve"]
    assert _changes(moving, change, lambda: moving.discount(1.0)) == _EXPECTED["moving flat curve"]
    assert _changes(moving, next_day, lambda: moving.discount(1.0)) == _EXPECTED["moving flat curve, next day"]


def test_quotes_that_are_lazy_objects() -> None:
    ObservableSettings().evaluation_date = _TODAY
    quote, spread = SimpleQuote(0.036), SimpleQuote(0.0)

    def change() -> None:
        quote.set_value(quote.value() + 0.001)

    def widen() -> None:
        spread.set_value(spread.value() + 0.001)

    implied = ImpliedStdDevQuote(OptionType.Call, SimpleQuote(0.05), quote, 0.05, 0.15)
    futures = EurodollarFuturesImpliedStdDevQuote(SimpleQuote(97.0), quote, quote, 97.0)
    index = EuriborSwapIsdaFixA(Period(5, TimeUnit.Years), FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    swap = ForwardSwapQuote(index, spread, Period(1, TimeUnit.Years))
    name = "implied standard deviation"
    assert _changes(implied, change, implied.value) == _EXPECTED[name]
    assert _changes(implied, change, implied.is_valid) == _EXPECTED[f"{name}, only asked whether it is valid"]
    assert _changes(futures, change, futures.value) == _EXPECTED[f"{name} of futures"]
    assert _changes(swap, widen, swap.value) == _EXPECTED["forward swap"]
    assert _changes(swap, widen, swap.start_date) == _EXPECTED["forward swap, asked for a date"]


def test_queued_update_survives_unregister_after_deferral_ends() -> None:
    settings, counter = ObservableSettings(), _Counter()
    settings.register_with(counter)
    settings.disable_updates(deferred=True)
    settings.notify_observers()
    settings.disable_updates(deferred=False)
    settings.unregister_with(counter)
    settings.enable_updates()
    assert counter.count == 1
    settings.enable_updates()
    assert counter.count == 1


def test_directly_queued_lazy_fixing_is_invalidated_after_mode_change() -> None:
    index = Euribor6M()
    day = Date.from_ymd(3, Month.January, 2025)

    class CachedFixing(LazyObject):
        rate: float | None = None

        def _perform_calculations(self) -> None:
            self.rate = index.past_fixing(day)

    cache = CachedFixing()
    index.register_with(cache)
    index.add_fixing(day, 0.03)
    cache.calculate()
    assert cache.rate == 0.03
    settings = ObservableSettings()
    settings.disable_updates(deferred=True)
    index.add_fixing(day, 0.04, force_overwrite=True)
    index.notify_observers()
    settings.disable_updates(deferred=False)
    index.unregister_with(cache)
    settings.enable_updates()
    cache.calculate()
    assert cache.rate == 0.04
