"""Tests for pquantlib.patterns.lazy_object.

# C++ parity: test-suite/lazyobject.cpp (v1.44.1) for the tests with a stock.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pquantlib.instruments.stock import Stock
from pquantlib.patterns.lazy_object import LazyObject, LazyObjectDefaults
from pquantlib.quotes.simple_quote import SimpleQuote


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


@pytest.fixture
def defaults() -> Iterator[LazyObjectDefaults]:
    settings = LazyObjectDefaults()
    always = settings.forwards_all_notifications()
    yield settings
    if always:
        settings.always_forward_notifications()
    else:
        settings.forward_first_notification_only()


class _Computer(LazyObject):
    def __init__(self) -> None:
        super().__init__()
        self.compute_count: int = 0
        self.result: int = -1

    def _perform_calculations(self) -> None:
        self.compute_count += 1
        self.result = 42


def test_calculate_runs_perform_calculations_once() -> None:
    c = _Computer()
    c.calculate()
    assert c.compute_count == 1
    assert c.result == 42

    # Second call: no recompute.
    c.calculate()
    assert c.compute_count == 1


def test_update_invalidates_cache_so_next_calculate_recomputes() -> None:
    c = _Computer()
    c.calculate()
    assert c.compute_count == 1

    c.update()
    c.calculate()
    assert c.compute_count == 2


def test_update_propagates_to_observers() -> None:
    c = _Computer()
    flag = _Flag()
    c.register_with(flag)
    c.calculate()
    c.update()
    assert flag.up


def _observed_stock() -> tuple[SimpleQuote, Stock, _Flag]:
    quote = SimpleQuote(0.0)
    stock = Stock(quote)
    flag = _Flag()
    stock.register_with(flag)
    return quote, stock, flag


def _check_first_only(quote: SimpleQuote, stock: Stock, flag: _Flag) -> None:
    stock.npv()
    quote.set_value(1.0)
    assert flag.up, "Observer was not notified of change"
    flag.up = False
    quote.set_value(2.0)
    assert not flag.up, "Observer was notified of second change"
    stock.npv()
    quote.set_value(3.0)
    assert flag.up, "Observer was not notified of change after recalculation"


def _check_all(quote: SimpleQuote, stock: Stock, flag: _Flag) -> None:
    stock.npv()
    quote.set_value(1.0)
    assert flag.up, "Observer was not notified of change"
    flag.up = False
    quote.set_value(2.0)
    assert flag.up, "Observer was not notified of second change"


def test_discarding_notifications(defaults: LazyObjectDefaults) -> None:
    """# C++ parity: test-suite/lazyobject.cpp, testDiscardingNotifications."""
    defaults.always_forward_notifications()
    quote, stock, flag = _observed_stock()
    stock.forward_first_notification_only()
    _check_first_only(quote, stock, flag)


def test_discarding_notifications_by_default(defaults: LazyObjectDefaults) -> None:
    """# C++ parity: test-suite/lazyobject.cpp, testDiscardingNotificationsByDefault."""
    defaults.forward_first_notification_only()
    _check_first_only(*_observed_stock())


def test_forwarding_notifications_by_default(defaults: LazyObjectDefaults) -> None:
    """# C++ parity: test-suite/lazyobject.cpp, testForwardingNotificationsByDefault."""
    defaults.always_forward_notifications()
    _check_all(*_observed_stock())


def test_forwarding_notifications(defaults: LazyObjectDefaults) -> None:
    """# C++ parity: test-suite/lazyobject.cpp, testForwardingNotifications."""
    defaults.forward_first_notification_only()
    quote, stock, flag = _observed_stock()
    stock.always_forward_notifications()
    _check_all(quote, stock, flag)


def test_notification_loop(defaults: LazyObjectDefaults) -> None:
    """# C++ parity: test-suite/lazyobject.cpp, testNotificationLoop."""
    defaults.always_forward_notifications()
    quote = SimpleQuote(0.0)
    s1, s2, s3 = Stock(quote), Stock(None), Stock(None)
    s2.register_with(s3)
    s1.register_with(s2)
    s3.register_with(s1)
    flag = _Flag()
    s3.register_with(flag)
    quote.set_value(2.0)
    assert flag.up, "Observer was not notified of change"
