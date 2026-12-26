"""Lazy objects.

# C++ parity: test-suite/lazyobject.cpp (v1.44.1). The other cases are in tests/patterns/test_lazy_object.py.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.lazy_object import LazyObject, LazyObjectDefaults
from pquantlib.quotes.simple_quote import SimpleQuote

from ..utilities import Flag


@pytest.fixture(autouse=True)
def _defaults() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    defaults = LazyObjectDefaults()
    always = defaults.forwards_all_notifications()
    yield
    if always:
        defaults.always_forward_notifications()
    else:
        defaults.forward_first_notification_only()


class _Failing(LazyObject):
    fail = False

    def _perform_calculations(self) -> None:
        qassert.require(not self.fail, "intentional failure")


def test_notification_after_failed_calculation() -> None:
    LazyObjectDefaults().forward_first_notification_only()

    q = SimpleQuote(0.0)
    s = _Failing()
    q.register_with(s)
    f = Flag()
    s.register_with(f)

    # a change after a calculation is forwarded
    s.calculate()
    q.set_value(1.0)
    assert f.is_up()
    f.lower()

    s.fail = True
    with pytest.raises(LibraryException, match="intentional failure"):
        s.calculate()
    assert not f.is_up(), "the failed calculation itself notified the observer"

    # and so is one after a calculation that failed
    s.fail = False
    q.set_value(2.0)
    assert f.is_up()
    f.lower()

    s.calculate()
    assert not f.is_up(), "the calculation itself notified the observer"

    # only the first change after a calculation is forwarded
    q.set_value(3.0)
    assert f.is_up()
    f.lower()
    q.set_value(4.0)
    assert not f.is_up(), "the observer was notified of a second change without a calculation"
