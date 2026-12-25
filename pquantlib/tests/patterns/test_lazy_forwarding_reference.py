"""Which notifications a lazy object passes on, compared with C++.

# C++ parity: ql/patterns/lazyobject.hpp (v1.43) and the calls of
# ``alwaysForwardNotifications`` in the instruments that hold another one.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.float_float_swaption import FloatFloatSwaption
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.stock import Stock
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.lazy_object import LazyObject, LazyObjectDefaults
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_EXPECTED: dict[str, Any] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/patterns/lazy/forwarding")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_YEAR = Period(1, TimeUnit.Years)


class _Counter:
    def __init__(self) -> None:
        self._n = 0

    def update(self) -> None:
        self._n += 1

    def take(self) -> int:
        n, self._n = self._n, 0
        return n


def _updates(held: LazyObject) -> list[int]:
    """What an observer sees of two updates without a calculation."""
    counter = _Counter()
    held.register_with(counter)
    seen: list[int] = []
    for _ in range(2):
        held.update()
        seen.append(counter.take())
    return seen


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _vanilla() -> VanillaSwap:
    return MakeVanillaSwap(Period(5, TimeUnit.Years), Euribor6M(_curve()), 0.03, _YEAR).build()


def _overnight() -> OvernightIndexedSwap:
    return MakeOIS(Period(5, TimeUnit.Years), Sofr(_curve()), 0.03, _YEAR).build()


def _nonstandard() -> NonstandardSwap:
    swap = _vanilla()
    fixed, floating = swap.fixed_schedule(), swap.floating_schedule()
    n, m = len(fixed) - 1, len(floating) - 1
    return NonstandardSwap(
        SwapType.Payer,
        [1.0] * n,
        [1.0] * m,
        fixed,
        [0.03] * n,
        swap.fixed_day_count(),
        floating,
        Euribor6M(_curve()),
        1.0,
        0.0,
        Actual360(),
    )


def _float_float() -> FloatFloatSwap:
    schedule, index = _vanilla().floating_schedule(), Euribor6M(_curve())
    return FloatFloatSwap(
        SwapType.Payer, 1.0, 1.0, schedule, index, Actual360(), schedule, index, Actual360()
    )


def _exercise() -> EuropeanExercise:
    return EuropeanExercise(Date.from_ymd(16, Month.September, 2016))


def test_default() -> None:
    assert LazyObjectDefaults().forwards_all_notifications() is _EXPECTED["default"]


def test_stock_in_each_state() -> None:
    quote = SimpleQuote(1.0)
    stock = Stock(quote)
    counter = _Counter()
    stock.register_with(counter)
    seen: dict[str, int] = {}
    value = 1.0

    def change(name: str) -> None:
        nonlocal value
        value += 1.0
        quote.set_value(value)
        seen[name] = counter.take()

    change("never calculated")
    stock.npv()
    change("calculated")
    change("not calculated since")
    stock.npv()
    change("calculated again")
    quote.reset()
    counter.take()
    with pytest.raises(LibraryException):
        stock.npv()
    change("calculation failed")
    change("after the failed one")
    stock.npv()
    stock.freeze()
    change("frozen")
    stock.unfreeze()
    seen["unfreeze"] = counter.take()
    change("after unfreeze")
    assert seen == _EXPECTED["stock"]


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("swap", _vanilla),
        ("overnight swap", _overnight),
        ("nonstandard swap", _nonstandard),
        ("float-float swap", _float_float),
    ],
)
def test_swap_on_its_own(name: str, make: Any) -> None:
    assert _updates(make()) == _EXPECTED[name]


def test_swap_of_a_swaption() -> None:
    for name, swap in (("swap", _vanilla()), ("overnight swap", _overnight())):
        Swaption(swap, _exercise())
        assert _updates(swap) == _EXPECTED[f"{name} of a swaption"]
    nonstandard = _nonstandard()
    NonstandardSwaption(nonstandard, _exercise())
    assert _updates(nonstandard) == _EXPECTED["nonstandard swap of a swaption"]
    float_float = _float_float()
    FloatFloatSwaption(float_float, _exercise())
    assert _updates(float_float) == _EXPECTED["float-float swap of a swaption"]


def test_instruments_of_a_composite() -> None:
    composite = CompositeInstrument()
    added, subtracted = _vanilla(), _vanilla()
    composite.add(added)
    assert _updates(added) == _EXPECTED["swap added to a composite"]
    composite.subtract(subtracted)
    assert _updates(subtracted) == _EXPECTED["swap subtracted from a composite"]


def test_deep_update_of_a_swaption_reaches_the_swap() -> None:
    # C++ parity: ``Swaption::deepUpdate``, swaption.cpp:153-156.
    swap = _vanilla()
    swaption = Swaption(swap, _exercise())
    counter = _Counter()
    swap.register_with(counter)
    swaption.deep_update()
    assert counter.take() == 1
